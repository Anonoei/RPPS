import asyncio
import sys

if sys.version_info < (3, 11):  # the tests wait with asyncio.timeout, which 3.11 added
    import async_timeout
    asyncio.timeout = async_timeout.timeout
