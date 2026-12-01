import cscwd_test_v1 as t
import sys
from pathlib import Path

original_setup = t.setup

def compatible_setup():
    m, train, test, segments, cfg = original_setup()

    original_read_table = m.read_table

    def compatible_read_table(path):
        rows = original_read_table(path)
        name = Path(path).name

        if name == "test_split_Depression_AVEC2017.csv":
            return [
                {
                    ("Participant_ID" if k == "participant_ID" else k): v
                    for k, v in row.items()
                }
                for row in rows
            ]

        if name == "full_test_split.csv":
            aliases = {
                "PHQ_Score": "PHQ8_Score",
                "PHQ_Binary": "PHQ8_Binary",
            }

            return [
                {
                    aliases.get(k, k): v
                    for k, v in row.items()
                }
                for row in rows
            ]

        return rows

    m.read_table = compatible_read_table
    return m, train, test, segments, cfg

if __name__ == "__main__":
    t.setup = compatible_setup

    sys.argv = [
        "cscwd_test_v1.py",
        "--stage", "evaluate",
        "--out", "test_frozen_v1",
        "--labels",
        "/root/autodl-tmp/DAIC-WOZ/full_test_split.csv"
    ]

    t.main()
