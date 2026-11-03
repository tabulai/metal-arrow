"""Adversarial empty-chunk exchange tests; public Arrow APIs only."""

import gc
import json
import math
import unittest
import weakref

from bench.s0.arrow_compat import import_arrow_table, normalize_empty_chunks

try:
    import pyarrow as pa
except ModuleNotFoundError:
    pa = None


class StreamProducer:
    def __init__(self, table):
        self.table = table

    def __arrow_c_stream__(self, requested_schema=None):
        return self.table.__arrow_c_stream__(requested_schema)


def logical(value):
    if isinstance(value, float) and math.isnan(value):
        return "NaN"
    if isinstance(value, list):
        return [logical(x) for x in value]
    if isinstance(value, dict):
        return {key: logical(item) for key, item in value.items()}
    return value


@unittest.skipIf(pa is None, "pyarrow unavailable")
class ArrowCompatTests(unittest.TestCase):
    def assert_take(self, table, indices):
        result = table.take(pa.array(indices, type=pa.int64()))
        result.validate(full=True)
        self.assertEqual(logical(result.to_pylist()), logical([table.to_pylist()[i] for i in indices]))

    def assert_report(self, table, report):
        self.assertTrue(report["chunk_count_and_lengths_preserved"])
        self.assertTrue(report["schema_metadata_preserved"])
        self.assertEqual(report["normalization_payload_copied_bytes"], 0)
        self.assertEqual(len(report["output_chunk_layout"]), table.num_columns)
        self.assertGreaterEqual(report["normalization_new_logical_buffer_bytes"], 0)
        json.dumps(report, allow_nan=False)
        for column in table.columns:
            for chunk in column.chunks:
                if not len(chunk):
                    self.assertEqual(chunk.offset, 0)

    def test_leading_middle_trailing_and_all_empty_chunks(self):
        source = pa.array([0, None, 2, 3], type=pa.int64())
        cases = {
            "leading": [source.slice(1, 0), source],
            "middle": [source.slice(0, 1), source.slice(2, 0), source.slice(1, 3)],
            "trailing": [source, source.slice(4, 0)],
            "all": [source.slice(1, 0), source.slice(3, 0)],
            "zero_chunks": [],
        }
        for name, chunks in cases.items():
            with self.subTest(case=name):
                table = pa.table({"value": pa.chunked_array(chunks, type=source.type)})
                direct, report = normalize_empty_chunks(table)
                self.assertEqual([len(c) for c in direct[0].chunks], [len(c) for c in chunks])
                self.assertEqual(direct.to_pylist(), table.to_pylist())
                self.assert_report(direct, report)
                imported, report = import_arrow_table(StreamProducer(table))
                self.assertEqual(imported.to_pylist(), table.to_pylist())
                self.assert_report(imported, report)
                self.assert_take(imported, [3, 1, 2, 3] if len(table) else [])

    def test_different_column_chunking_and_offset_alignment(self):
        left = pa.array([0, None, 2, 3])
        right = pa.array(["a", "b", None, "d"])
        table = pa.Table.from_arrays([
            pa.chunked_array([left.slice(0, 1), left.slice(1, 0), left.slice(1, 3)]),
            pa.chunked_array([right.slice(0, 0), right.slice(0, 2), right.slice(2, 0), right.slice(2, 2), right.slice(4, 0)]),
        ], names=["number", "text"])
        imported, report = import_arrow_table(StreamProducer(table))
        self.assertEqual(imported.to_pylist(), table.to_pylist())
        self.assertFalse(report["producer_chunking_claimed_preserved"])
        self.assert_report(imported, report)
        self.assert_take(imported, [3, 1, 2, 3, 0])
        self.assertEqual(imported.filter(pa.array([False, True, True, False])).to_pylist(), table.to_pylist()[1:3])

    def test_supported_primitive_empty_types(self):
        arrays = [pa.array([True, None, False]), pa.array([1.5, None, -0.0]),
                  pa.array(["", None, "c"], type=pa.large_string()),
                  pa.array([b"ab", None, b"cd"], type=pa.binary(2)),
                  pa.array([None, None, None], type=pa.null())]
        for source in arrays:
            with self.subTest(dtype=str(source.type)):
                table = pa.table({"v": pa.chunked_array([source.slice(0, 1), source.slice(2, 0), source.slice(1)])})
                fixed, report = import_arrow_table(StreamProducer(table))
                self.assert_report(fixed, report)
                self.assertEqual(logical(fixed.to_pylist()), logical(table.to_pylist()))
                self.assert_take(fixed, [2, 1, 0])

    def test_dictionary_payload_and_order_survive_normalization(self):
        dictionary = pa.array(["z", "a", "unused"])
        source = pa.DictionaryArray.from_arrays(pa.array([0, None, 1, 0], type=pa.int8()), dictionary, ordered=True)
        table = pa.table({"d": pa.chunked_array([source.slice(0, 1), source.slice(2, 0), source.slice(1)])})
        fixed, report = import_arrow_table(StreamProducer(table))
        self.assert_report(fixed, report)
        for chunk in fixed[0].chunks:
            self.assertTrue(chunk.type.ordered)
            self.assertEqual(chunk.dictionary.to_pylist(), dictionary.to_pylist())
            self.assertEqual(chunk.dictionary.buffers()[2].address, dictionary.buffers()[2].address)
        self.assert_take(fixed, [3, 1, 2, 0])
        all_empty, report = normalize_empty_chunks(pa.table({"d": pa.chunked_array([source.slice(2, 0), source.slice(1, 0)])}))
        self.assertEqual(len(all_empty[0].chunks), 2)
        self.assertEqual(all_empty[0].chunk(0).dictionary.to_pylist(), dictionary.to_pylist())

    def test_nested_dictionary_and_custom_field_metadata(self):
        dictionary = pa.DictionaryArray.from_arrays(pa.array([1, 0, 1], type=pa.int16()), pa.array(["a", "b"]))
        field = pa.field("code", dictionary.type, nullable=False, metadata={b"nested": b"yes"})
        source = pa.StructArray.from_arrays([dictionary], fields=[field])
        table = pa.table({"s": pa.chunked_array([source.slice(0, 1), source.slice(1, 0), source.slice(1)])})
        fixed, report = import_arrow_table(StreamProducer(table))
        self.assert_report(fixed, report)
        self.assertEqual(fixed[0].type[0].metadata, field.metadata)
        for chunk in fixed[0].chunks:
            self.assertEqual(chunk.field(0).dictionary.to_pylist(), ["a", "b"])
        self.assert_take(fixed, [2, 0, 1])

    def test_nonempty_payload_lifetime_and_repeated_exports(self):
        source = pa.array([1, 2, 3, 4])
        payload_address = source.buffers()[1].address
        table = pa.table({"v": pa.chunked_array([source.slice(0, 2), source.slice(2, 0), source.slice(2)])})
        producer = StreamProducer(table)
        producer_ref = weakref.ref(producer)
        first, report = import_arrow_table(producer)
        second, _ = import_arrow_table(producer)
        del source, table, producer
        gc.collect()
        self.assertIsNone(producer_ref())
        for imported in (first, second):
            self.assertEqual(imported.to_pylist(), [{"v": i} for i in (1, 2, 3, 4)])
            for chunk in imported[0].chunks:
                if len(chunk):
                    self.assertEqual(chunk.buffers()[1].address, payload_address)
            self.assert_take(imported, [3, 0, 2])
        self.assert_report(first, report)

    def test_identity_without_empty_chunks_and_bad_input(self):
        table = pa.table({"v": [1, 2, 3]}).slice(1)
        fixed, report = normalize_empty_chunks(table)
        self.assertIs(fixed, table)
        self.assertEqual(report["normalized_chunks"], [])
        self.assertFalse(report["metadata_objects_allocated"])
        self.assertEqual(fixed[0].chunk(0).offset, 1)
        with self.assertRaises(TypeError):
            normalize_empty_chunks([1, 2])
        with self.assertRaises(TypeError):
            import_arrow_table({"value": [1, 2]})

    def test_geoarrow_nested_slices_metadata_and_null_empty_distinction(self):
        try:
            import geopandas as gpd
            import shapely
        except ModuleNotFoundError as exc:
            self.skipTest(str(exc))
        from bench.s0.geo_probe import _geometry_fixtures, _large_lists
        for layout in (True, False):
            for kind, geometries in _geometry_fixtures(shapely).items():
                frame = gpd.GeoDataFrame({"id": range(4)}, geometry=geometries, crs="EPSG:4326")
                table = pa.table(frame.to_arrow(geometry_encoding="geoarrow", interleaved=layout, include_z=False))
                for large in (False, True) if kind != "point" else (False,):
                    with self.subTest(layout=layout, kind=kind, large=large):
                        array = table["geometry"].chunk(0)
                        array = _large_lists(array, pa) if large else array
                        field = table.schema.field("geometry").with_type(array.type)
                        metadata = dict(field.metadata)
                        original_extension = json.loads(metadata[b"ARROW:extension:metadata"])
                        original_extension["edges"] = "spherical"
                        metadata[b"ARROW:extension:metadata"] = json.dumps(original_extension).encode()
                        metadata[b"opaque"] = b"preserved"
                        schema = pa.schema([field.with_metadata(metadata)], metadata={b"schema": b"preserved"})
                        source = pa.Table.from_arrays([pa.chunked_array([
                            array.slice(2, 0), array.slice(0, 2), array.slice(2, 0),
                            array.slice(2), array.slice(4, 0),
                        ])], schema=schema)
                        fixed, report = import_arrow_table(StreamProducer(source))
                        self.assert_report(fixed, report)
                        self.assertTrue(fixed.schema.equals(schema, check_metadata=True))
                        self.assertEqual(logical(fixed.to_pylist()), logical(source.to_pylist()))
                        self.assertEqual(fixed[0].is_valid().to_pylist(), [True, False, True, True])
                        self.assert_take(fixed, [3, 1, 2, 3, 0])


if __name__ == "__main__":
    unittest.main()
