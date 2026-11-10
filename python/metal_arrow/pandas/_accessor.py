"""Public ``df.ma`` and ``s.ma`` pandas extension accessors via ``pandas.api.extensions``."""

from collections.abc import Mapping
import warnings

from .. import _table
from .._table import Column, GroupBy, Table

__all__ = ["DataFrameAccessor", "SeriesAccessor", "register_accessors"]


class DataFrameAccessor:
    """Public ``df.ma`` accessor bridging pandas DataFrames into resident ``metal_arrow.Table`` pipelines."""

    def __init__(self, pandas_obj):
        self._obj = pandas_obj

    def to_table(self, *, preserve_index=False, context=None, execution=None) -> Table:
        return _table.from_pandas(
            self._obj,
            preserve_index=preserve_index,
            context=context,
            execution=execution,
        )

    def __call__(self, *, preserve_index=False, context=None, execution=None) -> Table:
        return self.to_table(
            preserve_index=preserve_index,
            context=context,
            execution=execution,
        )

    def filter(self, predicate, *, null_selection="drop", overflow="checked", execution=None) -> Table:
        return self.to_table(execution=execution).filter(
            predicate,
            null_selection=null_selection,
            overflow=overflow,
            execution=execution,
        )

    def filter_where(self, column, op, value, *, execution=None) -> Table:
        return self.to_table(execution=execution).filter_where(
            column,
            op,
            value,
            execution=execution,
        )

    def select(self, *cols_or_exprs, **named_exprs) -> Table:
        return self.to_table().select(*cols_or_exprs, **named_exprs)

    def project(self, expressions=None, *, overflow="checked", execution=None, **named_exprs) -> Table:
        return self.to_table(execution=execution).project(
            expressions,
            overflow=overflow,
            execution=execution,
            **named_exprs,
        )

    def with_columns(self, *expressions, overflow="checked", execution=None, **named_exprs) -> Table:
        if not expressions and "expressions" in named_exprs and (
            named_exprs["expressions"] is None or isinstance(named_exprs["expressions"], Mapping)
        ):
            expr_arg = named_exprs.pop("expressions")
            expressions = () if expr_arg is None else (expr_arg,)
        return self.to_table(execution=execution).with_columns(
            *expressions,
            overflow=overflow,
            execution=execution,
            **named_exprs,
        )

    def join(
        self,
        other,
        on,
        *,
        right_on=None,
        how="inner",
        null_keys="never",
        uniqueness="any",
        suffixes=("_x", "_y"),
        max_output_rows=0,
        execution=None,
    ) -> Table:
        return self.to_table(execution=execution).join(
            other,
            on,
            right_on=right_on,
            how=how,
            null_keys=null_keys,
            uniqueness=uniqueness,
            suffixes=suffixes,
            max_output_rows=max_output_rows,
            execution=execution,
        )

    def groupby(
        self,
        *by,
        order="first",
        drop_null_keys=True,
        overflow="checked",
        float_equivalence="numeric",
        max_cardinality=0,
        execution=None,
    ) -> GroupBy:
        return self.to_table(execution=execution).groupby(
            *by,
            order=order,
            drop_null_keys=drop_null_keys,
            overflow=overflow,
            float_equivalence=float_equivalence,
            max_cardinality=max_cardinality,
            execution=execution,
        )

    def sort_by(self, by, *, ascending=True, nulls="last", execution=None) -> Table:
        return self.to_table(execution=execution).sort_by(
            by,
            ascending=ascending,
            nulls=nulls,
            execution=execution,
        )

    def top_k(
        self,
        k,
        order_by,
        *,
        by=None,
        group_order="first",
        nulls="last",
        float_equivalence="numeric",
        drop_null_keys=True,
        drop_null_order=True,
        max_cardinality=0,
        execution=None,
    ) -> Table:
        return self.to_table(execution=execution).top_k(
            k,
            order_by,
            by=by,
            group_order=group_order,
            nulls=nulls,
            float_equivalence=float_equivalence,
            drop_null_keys=drop_null_keys,
            drop_null_order=drop_null_order,
            max_cardinality=max_cardinality,
            execution=execution,
        )

    def head(self, n=5) -> Table:
        return self.to_table().head(n)

    def slice(self, offset, length=None) -> Table:
        return self.to_table().slice(offset, length)

    def take(self, indices, *, null_selection="emit_null", execution=None) -> Table:
        return self.to_table(execution=execution).take(
            indices,
            null_selection=null_selection,
            execution=execution,
        )

    def count(self, predicate=None, *, overflow="checked", execution=None) -> int:
        return self.to_table(execution=execution).count(
            predicate,
            overflow=overflow,
            execution=execution,
        )


class SeriesAccessor:
    """Public ``s.ma`` accessor bridging pandas Series into resident ``metal_arrow.Column`` operations."""

    def __init__(self, pandas_obj):
        self._obj = pandas_obj

    def to_column(self, *, context=None, execution=None) -> Column:
        return _table.from_pandas(self._obj, context=context, execution=execution)

    def __call__(self, *, context=None, execution=None) -> Column:
        return self.to_column(context=context, execution=execution)

    def take(self, indices, *, null_selection="emit_null", execution=None) -> Column:
        return self.to_column(execution=execution).take(
            indices,
            null_selection=null_selection,
            execution=execution,
        )

    def filter(self, mask, *, null_selection="drop", execution=None) -> Column:
        return self.to_column(execution=execution).filter(
            mask,
            null_selection=null_selection,
            execution=execution,
        )

    def sort_indices(self, *, ascending=True, nulls="last", execution=None) -> Column:
        return self.to_column(execution=execution).sort_indices(
            ascending=ascending,
            nulls=nulls,
            execution=execution,
        )

    def to_dlpack(self, *, device="cpu", context=None, execution=None):
        if device not in ("cpu", "metal"):
            raise ValueError("device must be 'cpu' or 'metal'")
        col = self.to_column(context=context, execution=execution)
        if getattr(col, "num_chunks", 1) != 1:
            col = col.combine_chunks(execution=execution)
        return col.metal_dlpack() if device == "metal" else col


def register_accessors():
    """Idempotently register the public ``df.ma`` and ``s.ma`` pandas accessors."""
    import pandas as pd

    existing_df = getattr(pd.DataFrame, "ma", None)
    if existing_df is not DataFrameAccessor:
        with warnings.catch_warnings():
            if getattr(existing_df, "__module__", None) == __name__:
                warnings.simplefilter("ignore", UserWarning)
            pd.api.extensions.register_dataframe_accessor("ma")(DataFrameAccessor)

    existing_s = getattr(pd.Series, "ma", None)
    if existing_s is not SeriesAccessor:
        with warnings.catch_warnings():
            if getattr(existing_s, "__module__", None) == __name__:
                warnings.simplefilter("ignore", UserWarning)
            pd.api.extensions.register_series_accessor("ma")(SeriesAccessor)
