"""CPU-only regression check used after the V1 incomplete-result failure.

Run from the checkout root with its root and python/ on PYTHONPATH. This checks
setup and repeated registration without creating a Metal context or large data.
"""
import numpy as np
import pandas as pd
import duckdb
from bench.h2o_join_materialize import code_frames
from bench.h2o_join_pandas import duck_sql, result_sources, duck_code_query

left = pd.DataFrame({'id3': np.array([3, 1, 2], np.int32), 'v1': np.array([30., 10., 20.]),
                     'id4': pd.Categorical(['b', 'a', 'b'], categories=['a', 'b'])})
right = pd.DataFrame({'id3': np.array([1, 3], np.int32), 'v2': np.array([100., 300.]),
                      'id4': pd.Categorical(['y', 'x'], categories=['x', 'y'])})
connection = duckdb.connect(':memory:', config={'threads': '20'})
for side, frame in zip(('left', 'right'), code_frames(left, right, 'id3')):
    connection.register('h2o_join_' + side, frame)
sql = duck_sql(left, right, 'id3', 'inner')
plan = '\n'.join(row[1] for row in connection.execute('EXPLAIN ' + sql).fetchall())
assert plan.count('PANDAS_SCAN') >= 2
assert connection.execute("SELECT current_setting('threads')").fetchall()[0][0] == 20
sources = result_sources(left, right, 'id3')
for repeat in range(3):
    result = duck_code_query(connection, left, right, 'id3', 'inner', sources, {}, sql)
    expected = left.merge(right, on='id3', how='inner')
    pd.testing.assert_frame_equal(result.sort_values('id3').reset_index(drop=True),
                                  expected[result.columns].sort_values('id3').reset_index(drop=True))
connection.close()
print('DuckDB', duckdb.__version__, 'setup + EXPLAIN + fully consumed threads query + 3 re-registrations/full joins passed; no Metal calls.')
