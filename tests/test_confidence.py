import json
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
from streamlit.dataframe_util import convert_pandas_df_to_arrow_bytes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Src"))
from views.advanced import confidence_table


def test_confidence_arrow_metadata():
    bands = pd.DataFrame(
        [[2026, "50%–60%", 1, 1.0, 0.55, 0.0], [2026, "60%–70%", 0, 0.0, float("nan"), float("nan")]],
        columns=["年份", "融合信心", "场次", "覆盖率", "平均信心", "命中率"],
    )
    bands.attrs["games"] = [{"gap": float("nan"), "event": "internal-game"}]
    bands.attrs["periods"] = [{"场次": 1}]
    styled = confidence_table(bands)
    assert not styled.data.attrs
    assert len(bands.attrs["games"]) == len(bands.attrs["periods"]) == 1
    assert "—" in styled.to_html() and "0.00%" in styled.to_html()
    raw = convert_pandas_df_to_arrow_bytes(styled.data)
    assert b"internal-game" not in raw
    table = pa.ipc.open_stream(raw).read_all()
    json.loads(table.schema.metadata[b"pandas"], parse_constant=lambda s: int(s))
    pd.testing.assert_frame_equal(table.to_pandas(), bands)
