# -*- coding: utf-8 -*-
"""Probe the remote MiniPile parquet through HTTP range requests (no full download)."""
import fsspec
import pyarrow.parquet as pq

URL = ("https://hf-mirror.com/datasets/JeanKaddour/minipile/resolve/main/"
       "data/train-00000-of-00012-6fbcb5acda05b3c0.parquet")

fs = fsspec.filesystem("http", block_size=2 ** 20)
with fs.open(URL, "rb") as f:
    pf = pq.ParquetFile(f)
    md = pf.metadata
    print("rows", md.num_rows, "row_groups", md.num_row_groups)
    print("columns", [md.schema.column(i).name for i in range(md.num_columns)])
    for i in range(min(3, md.num_row_groups)):
        rg = md.row_group(i)
        print("row_group", i, "rows", rg.num_rows, "bytes", rg.total_byte_size)
    rg = md.row_group(0)
    print("first rg columns:", [(rg.column(j).path_in_schema, rg.column(j).total_compressed_size)
                                for j in range(rg.num_columns)])
