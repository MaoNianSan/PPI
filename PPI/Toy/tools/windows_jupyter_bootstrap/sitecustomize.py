"""Windows Jupyter bootstrap: set event loop policy before kernel starts.

Installed into PYTHONPATH by run_toy.py before executing notebook rendering.
Only affects Windows; no effect on other platforms.
"""

import asyncio
import sys

if sys.platform.startswith("win"):
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
