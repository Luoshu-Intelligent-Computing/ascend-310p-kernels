"""Read the concurrent 4096-launch K2c experiment, not the isolated block probe."""
import csv
import json
from pathlib import Path
import sqlite3
from statistics import median
import sys


def summarize(prof):
    device = prof / 'device_0'
    opfile, = (prof / 'mindstudio_profiler_output').glob('op_summary_*.csv')
    with opfile.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4096 and all(r['Op Name'] == 'k2_w4' and r['Block Num'] == '8' for r in rows)
    freq = float(json.loads((device / 'info.json.0').read_text())['DeviceInfo'][0]['aic_frequency'])
    db = sqlite3.connect((device / 'sqlite/aicore.db').resolve().as_uri()+'?mode=ro', uri=True)
    times = dict(db.execute('SELECT coreid, SUM(CAST(task_cyc AS INTEGER)) '
                            'FROM AICoreOriginalData GROUP BY coreid'))
    vec = dict(db.execute("SELECT coreid, value FROM MetricSummary WHERE metric='vec_ratio'"))
    assert len(times) == 8 and all(c in vec and 0 < vec[c] <= 1 for c in times)
    per_core = {c: v/freq/len(rows) for c,v in times.items()}
    print(json.dumps(dict(profile=prof.name, calls=len(rows), MHz=freq, cycles=times,
                          per_call_core_us=per_core, per_call_vec_us={c:t*vec[c] for c,t in per_core.items()},
                          hwts_task_p50_us=median(float(r['Task Duration(us)']) for r in rows))))


if __name__ == '__main__':
    prof, = Path(sys.argv[1]).glob('PROF_*')
    summarize(prof)
