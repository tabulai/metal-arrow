"""Fused TPC-H plans on files that make the GPU decode a part of the pages, while the CPU decodes the others."""

import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

import metal_arrow as ma
from metal_arrow.parquet import _plugin
from test_tpch_customer_orders import (CODES, END, PLANS, START, Tables, q04, q06, q12, q13, q18, q21, q22,
                                       random_tables)
from tpch_tables import DAY, FEW_VALUES, MONEY, NUMBER, Customer, Order, array, table, write_table


class GpuPageTests(unittest.TestCase):
    def setUp(self):
        ctx = ma.get_context()
        if not ctx.metal or not hasattr(_plugin(ctx.lib), "metal_arrow_tpch_q22"):
            self.skipTest("requires the Metal TPC-H fused routes")
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def answer(self, query, declines=False):
        """The plan's rows, or None if it declines, and by how much it raised the runtime's counters."""
        before = ma.get_context().counters()
        got = PLANS[query](self.root)
        after = ma.get_context().counters()
        self.assertEqual(got is None, declines, query.__name__)
        rows = None if declines else list(zip(*got.to_pydict().values()))
        return rows, {name: after[name] - before[name] for name in after}

    def many_groups(self, rng):
        """Random tables in so many row groups that the GPU gets some of the number pages."""
        t = random_tables(rng, orders=4000)
        t.options["required"] = True  # without definition levels the GPU can decode pages of any size
        for name, groups in (("lineitem", 700), ("orders", 300), ("customer", 90)):
            rows = len(getattr(t, name))
            cuts = sorted(rng.randrange(rows + 1) for _ in range(groups - 1))
            t.sizes[name] = [end - begin for begin, end in zip([0, *cuts], [*cuts, rows])]
        return t

    def test_number_pages(self):
        # The plans give pages to the GPU if they have enough other work, which they judge by the number of row groups.
        # That adds one to the operations of the GPU, which are otherwise as many as here.
        operations = {q04: 3, q06: 1, q12: 1, q18: 1, q21: 1}
        for seed in range(3):
            rng = random.Random(seed)
            t = self.many_groups(rng)
            if seed:
                t.options["dictionary"] = lambda group: rng.choice([FEW_VALUES, FEW_VALUES, False, True])
                t.options["codec"] = lambda group: rng.choice(["zstd", "zstd", "zstd", "none"])
            t.write(self.root)
            for query in PLANS:
                with self.subTest(seed=seed, plan=query.__name__):
                    got, counted = self.answer(query)
                    self.assertEqual(got, query(t))
                    if query in operations:
                        self.assertEqual(counted["gpu_operations"], operations[query] + 1)

    def test_group_that_no_plan_reads(self):
        # One row group is compressed with Snappy, which the plans do not support. If it is the first one of a large
        # table, they decline at once, otherwise when they come to it, while the GPU works on pages of others.
        t = self.many_groups(random.Random(4))
        t.write(self.root)
        for name, plans in (("lineitem", (q04, q06, q12, q18, q21)), ("orders", (q04, q12, q13, q18, q21, q22)),
                            ("customer", (q13, q18, q22))):
            path, columns, sizes = self.root / f"{name}.parquet", table(name, getattr(t, name), True), t.sizes[name]
            groups = [group for group, rows in enumerate(sizes) if rows]
            for group in (groups[0], groups[len(groups) // 2], groups[-1]):
                write_table(path, columns, sizes, codec=lambda i, group=group: "snappy" if i == group else "zstd")
                for query in plans:
                    with self.subTest(table=name, group=group, plan=query.__name__):
                        counted = self.answer(query, declines=True)[1]
                        if group == groups[0] and name != "customer":
                            self.assertEqual(counted["gpu_command_buffers"], 0)
                        elif query not in (q13, q22):  # these have too little work here to need the GPU's help
                            self.assertGreater(counted["gpu_command_buffers"], 0)
            write_table(path, columns, sizes)
            for query in plans:
                with self.subTest(table=name, plan=query.__name__):
                    self.assertEqual(self.answer(query)[0], query(t))

    def test_number_pages_with_levels(self):
        # Pages of columns that may have nulls go to the GPU if they have 8,192 rows or more. The small ones of this
        # file only make the plan expect more work for the CPU.
        rng = np.random.default_rng(1)
        sizes = [8192, 1, 8193, 5, 8191, 0, 9000, 2] * 80
        rows = sum(sizes)
        day, discount = rng.integers(START - 50, END + 50, rows), rng.integers(0, 11, rows)
        quantity, price = 100 * rng.integers(1, 51, rows), rng.integers(0, 10**7, rows)
        columns = {"l_shipdate": array(day, DAY), "l_discount": array(discount, MONEY),
                   "l_quantity": array(quantity, MONEY), "l_extendedprice": array(price, MONEY)}
        write_table(self.root / "lineitem.parquet", pa.table(columns), sizes)
        got, counted = self.answer(q06)
        chosen = (day >= START) & (day < END) & (discount >= 5) & (discount <= 7) & (quantity < 2400)
        self.assertEqual(got, [(int((price * discount)[chosen].sum()),)])
        self.assertEqual(counted["gpu_operations"], 2)

    def test_comments(self):
        # The GPU gets a part of Q13's comments if the CPU needs longer for the others than the GPU for these. That
        # takes about 60 MB in the file. The lanes only use what the GPU decodes if most of the text consists of short
        # pieces that are new or were there before: here nine random letters, then one of 64 pieces of seven. Zstd finds
        # most of these again from level 3 on.
        rng = np.random.default_rng(2)
        text = rng.integers(33, 127, (7 << 20, 16), np.uint8)
        text[:, 9:] = rng.integers(33, 127, (64, 7), np.uint8)[rng.integers(0, 64, len(text))]
        kind = rng.integers(0, 100, len(text))
        for of, word in ((1, b"special"), (2, b"requests"), (3, b"special requests"), (4, b"special,requests")):
            text[kind == of, :len(word)] = np.frombuffer(word, np.uint8)
        # Comments of up to 156 letters, which begin and end anywhere.
        ends = np.cumsum(rng.integers(0, 157, text.size // 78 - 2000, np.int32), dtype=np.int32)
        comments = pa.StringArray.from_buffers(len(ends) - 1, pa.py_buffer(ends), pa.py_buffer(text))
        excluded = pc.match_substring_regex(comments, "(?s)special.*requests").to_numpy(zero_copy_only=False)
        orders = rng.integers(1, 100000, len(comments))
        customers = np.arange(100, 100100)
        counts = np.bincount(orders[~excluded], minlength=customers[-1] + 1)[customers]
        expected = [(int(k), int(n)) for k, n in zip(*np.unique(counts, return_counts=True))]
        expected.sort(key=lambda row: (-row[1], -row[0]))
        self.assertGreater(excluded.sum(), 50000)
        write_table(self.root / "customer.parquet", pa.table({"c_custkey": customers}))
        fields = {"o_custkey": NUMBER, "o_comment": pa.string()}
        sizes = [2400] * (len(orders) // 2400) + [len(orders) % 2400]
        for required in (True, False):
            schema = pa.schema([pa.field(name, kind, nullable=not required) for name, kind in fields.items()])
            write_table(self.root / "orders.parquet", pa.table([orders, comments], schema), sizes, compression_level=3)
            for attempt in (1, 2):  # the first time, the GPU may be too late for the lanes
                got, counted = self.answer(q13)
                with self.subTest(required=required, attempt=attempt):
                    self.assertEqual(got, expected)
                    # Two are for counting the orders of customers. The others decode comments.
                    self.assertGreater(counted["gpu_command_buffers"], 2)
        # The last row group is one that the plan does not read. By then the GPU works on others.
        write_table(self.root / "orders.parquet", pa.table([orders, comments], schema), sizes, compression_level=3,
                    codec=lambda group: "gzip" if group == len(sizes) - 1 else "zstd")
        self.assertGreater(self.answer(q13, declines=True)[1]["gpu_command_buffers"], 0)

    def test_more_orders_than_the_cpu_marks(self):
        # Beyond 20,971,520 orders, the GPU marks the customers that have some. It also decodes a part of the keys if
        # the many row groups of customers keep the CPU busy.
        rng = np.random.default_rng(3)
        rows, group = (20 << 20) + 12345, 100000
        some = rng.integers(1, 40000, 5000)
        keys = np.resize(some, rows)
        # Customers with a large balance and one order, at the ends of row groups and of the table. Among them are those
        # with the smallest and the largest key.
        ends = [0, group - 1, group, 7 * group - 1, 7 * group, (20 << 20) - 1, 20 << 20, rows - 1]
        buyers = [50001, 50002, 1, 50003, 50004, 50099, 50005, 50006]
        keys[ends] = buyers
        write_table(self.root / "orders.parquet", pa.table({"o_custkey": keys}),
                    [group] * (rows // group) + [rows % group])
        t = Tables()
        t.customer = [Customer(k, "", f"{CODES[k % 7]}-1", 2000 if k == 1 or k >= 50000 else k % 1000)
                      for k in range(1, 50100)]
        t.orders = [Order(0, k, "O", 0, 0, "", "") for k in {*some.tolist(), *buyers}]
        expected = q22(t)
        for groups, operations in ((3, 1), (150, 2)):
            size = len(t.customer) // groups
            write_table(self.root / "customer.parquet", table("customer", t.customer),
                        [size] * (groups - 1) + [len(t.customer) - size * (groups - 1)])
            with self.subTest(groups=groups):
                got, counted = self.answer(q22)
                self.assertEqual(got, expected)
                self.assertEqual(counted["gpu_operations"], operations)


if __name__ == "__main__":
    unittest.main()
