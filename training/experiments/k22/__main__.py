from time import monotonic

start = monotonic()
from .runner import main

raise SystemExit(main(start))
