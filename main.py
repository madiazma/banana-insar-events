"""Command-line entry point.

    python main.py hyp3 submit|status|download   # Sentinel-1 burst pairs (INSAR_LOOKS, INSAR_ORBIT)
    python main.py decorrelation                 # coherence by class and temporal baseline
    python main.py events                        # event detector
    python main.py nisar read|analyze            # NISAR L-band GSLC subsets and coherence
    python main.py geometries                    # descending versus ascending agreement
    python main.py bands                         # C-band versus L-band contrast
    python main.py validation                    # Sentinel-2 NDVI check of the main event
    python main.py figures [1 2 ...]             # manuscript figures
"""
import sys


def main(argv):
    if not argv:
        print(__doc__)
        return
    step, args = argv[0], argv[1:]
    if step == "hyp3":
        from insar_events import hyp3_series
        {"submit": hyp3_series.submit, "status": hyp3_series.status, "download": hyp3_series.download}[args[0]]()
    elif step == "decorrelation":
        from insar_events import decorrelation
        decorrelation.run()
    elif step == "events":
        from insar_events import events
        events.detect()
    elif step == "nisar":
        from insar_events import nisar
        {"read": nisar.read, "analyze": nisar.analyze}[args[0]]()
    elif step == "geometries":
        from insar_events import geometry_comparison
        geometry_comparison.run()
    elif step == "bands":
        from insar_events import band_comparison
        band_comparison.run()
    elif step == "validation":
        from insar_events import validation
        validation.run()
    elif step == "figures":
        from insar_events import figures
        figures.run(args or None)
    else:
        raise SystemExit(f"Unknown step: {step}\n{__doc__}")


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
