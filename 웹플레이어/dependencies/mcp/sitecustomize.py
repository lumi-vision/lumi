import sys
sys.dont_write_bytecode = True
for stream in (sys.stdout, sys.stderr):
    if stream is not None:
        stream.reconfigure(encoding="utf-8")
import pywin32_bootstrap
