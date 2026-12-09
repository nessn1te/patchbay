import asyncio

from mcp import Client

from patchbay.mcp_server import build_server


def test_agent_can_make_a_bed(live_api, tmp_path):
    async def go():
        async with Client(build_server(live_api, save_dir=tmp_path)) as c:
            names = {t.name for t in (await c.list_tools()).tools}
            assert {"make_bed", "compare_patch", "make_image", "job_status", "list_levels"} <= names
            r = await c.call_tool("make_bed", {"level": 3, "scene": "rooftop", "duration": 3})
            assert not r.is_error
            text = r.content[0].text
            assert '"state": "done"' in text and "rooftop" in text
            r = await c.call_tool("compare_patch", {"level": 6, "duration": 2, "seed": 3})
            assert not r.is_error
            r = await c.call_tool("make_bed", {"level": 1, "patch": "missing"})
            assert r.is_error and "No audio patch" in r.content[0].text

    asyncio.run(go())
    assert len(list(tmp_path.glob("*.wav"))) == 3
