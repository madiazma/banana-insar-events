from dataclasses import replace

from . import config as cfg
from .common import logger, write_csv
from .events import Parameters, detect

LOG = logger("sensitivity")
OUT = cfg.OUTPUT / "sensitivity"
K_VALUES = (2.0, 2.5, 3.0, 4.0)
MIN_PAIRS = (2, 3, 4, 5)


def run():
    rows = []
    for k in K_VALUES:
        for m in MIN_PAIRS:
            params = replace(Parameters(), k_sigma=k, min_pairs=m)
            _, s = detect(**cfg.MAIN_SERIES, params=params, out_dir=OUT / f"k{k}_m{m}")
            rows.append({"k": k, "min_pairs": m, "threshold": s["threshold"], "event_percent": s["event_percent"],
                         "events": s["events"], "event_area_ha": s["event_area_ha"]})
            LOG.info(rows[-1])
    write_csv(OUT / "sensitivity.csv", rows)
    return rows


if __name__ == "__main__":
    run()
