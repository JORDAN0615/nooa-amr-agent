"""網頁 UI 的小地圖（robot/minimap.py + frontend/server.py minimap_loop）。

Jordan 2026-12-15：「每次有新的目標點後就會重新有新的路線出現；巡檢走到第一站，到了之後就不會有路線，
然後開始有下一個目的就又出現新的路線。」Nav2 結束時不會清掉 /plan，所以要看導航狀態。

1. 單元：目標在跑才給路線；到站（成功、失敗、取消）路線消失；換新目標時舊路線不能留；路線太長會抽樣、終點保留
2. 地圖：OccupancyGrid 轉 PNG（上 = map +y），同一張圖重收不換版本、換圖版本 +1
3. 跟假車整合：開網頁才訂 /map、/plan；兩站導航，每站各自出現路線、到站消失；網頁關掉就不收 /plan

假 rosbridge，不連車、不連模型。執行：uv run python -m robot.test.test_minimap
"""
import asyncio
import io
from types import SimpleNamespace

from PIL import Image

from robot.fake_rosbridge import serve
from robot.minimap import MinimapFeed, grid_cells, map_png, thin
from robot.ros2_backend import Ros2Backend

PORT = 9260
URL = f"ws://127.0.0.1:{PORT}"


class StubRos:
    def __init__(self):
        self.cbs, self.subs = {}, set()

    def on_message(self, t, fn):
        self.cbs.setdefault(t, []).append(fn)

    def off_message(self, t, fn):
        self.cbs[t].remove(fn)

    def latest(self, t, max_age_s):
        return None

    async def subscribe(self, t, typ, throttle_ms=0, queue_length=1):
        self.subs.add(t)

    async def unsubscribe(self, t):
        self.subs.discard(t)

    def pub(self, t, msg):
        for fn in self.cbs.get(t, []):
            fn(msg)


def status(*goals):
    return {"status_list": [{"goal_info": {"goal_id": {"uuid": [g] * 16}, "stamp": {"sec": g, "nanosec": 0}},
                             "status": s} for g, s in goals]}


def plan(*pts):
    return {"poses": [{"pose": {"position": {"x": x, "y": y, "z": 0.0}}} for x, y in pts]}


def grid(w, h, data, origin=(-1.0, -2.0), res=0.5):
    return {"info": {"width": w, "height": h, "resolution": res,
                     "origin": {"position": {"x": origin[0], "y": origin[1], "z": 0.0}}}, "data": data}


async def unit_path_follows_goals():
    ros = StubRos()
    f = MinimapFeed(ros, "/nav_status")
    await f.attach()
    assert {"/map", "/plan", "/nav_status"} <= ros.subs, ros.subs
    pose = {"x": 0.0, "y": 0.0, "yaw": 90.0}

    ros.pub("/plan", plan((0, 0), (1, 1)))            # 沒有目標在跑（例如只是試算）：不畫
    assert f.snapshot(pose)["path"] is None

    ros.pub("/nav_status", status((1, 2)))            # 第一站出發
    assert f.snapshot(pose)["path"] is None, "還沒收到這個目標的路線"
    ros.pub("/plan", plan((0, 0), (1, 0), (2, 0)))
    s = f.snapshot(pose)
    assert s["path"] == [(0, 0), (1, 0), (2, 0)] and s["goal"] == [2, 0], s
    ros.pub("/plan", plan((0.5, 0), (2, 0.1)))         # 導航中重算：換成新的
    assert f.snapshot(pose)["path"] == [(0.5, 0), (2, 0.1)]

    ros.pub("/nav_status", status((1, 4)))            # 到站：路線消失（/plan 不會被清掉，但不能再畫）
    s = f.snapshot(pose)
    assert s["path"] is None and s["goal"] is None, s

    ros.pub("/nav_status", status((1, 4), (2, 1)))    # 下一站出發：上一站的路線不能冒出來
    assert f.snapshot(pose)["path"] is None
    ros.pub("/plan", plan((2, 0), (2, 5)))
    assert f.snapshot(pose)["goal"] == [2, 5]

    ros.pub("/nav_status", status((2, 2), (3, 2)))    # 同時有兩個（例如跟隨換目標）：用最新的那個
    assert f.goal_key == tuple([3] * 16) and f.snapshot(pose)["path"] is None
    for end in (5, 6):                                # 取消、失敗也一樣消失
        ros.pub("/nav_status", status((4, 2)))
        ros.pub("/plan", plan((0, 0), (1, 1)))
        ros.pub("/nav_status", status((4, end)))
        assert f.snapshot(pose)["path"] is None, end

    s = f.snapshot(pose)
    assert s["type"] == "minimap" and s["pose"] == {"x": 0.0, "y": 0.0, "yaw": 90.0} and s["map"] is None, s
    assert f.snapshot(None)["pose"] is None

    await f.detach()
    assert "/plan" not in ros.subs and "/map" not in ros.subs and not ros.cbs["/plan"], ros.subs
    print("  ✅ 路線：目標在跑才畫，到站／取消／失敗就消失，下一站等自己的路線（不留上一站的）")


def unit_thin_and_map():
    pts = [(float(i), 0.0) for i in range(1000)]
    t = thin(pts, 150)
    assert len(t) <= 150 and t[0] == pts[0] and t[-1] == pts[-1], len(t)
    assert thin(pts[:5], 150) == pts[:5]

    # 3 x 2 格：第 0 列（y 最小）= 沒掃到、空地、牆；第 1 列 = 空地、空地、50（還算空地）
    msg = grid(3, 2, [-1, 0, 100, 0, 0, 50])
    c = grid_cells(msg)
    assert c.tolist() == [[0, 1, 2], [1, 1, 1]], c.tolist()
    im = Image.open(io.BytesIO(map_png(msg, px_per_cell=2)))
    assert im.size == (6, 4), im.size
    # PNG 上面是 map 的 y 最大：左下角那格是「沒掃到」，右下是牆
    assert im.getpixel((0, 3)) == (20, 24, 30) and im.getpixel((5, 3)) == (182, 190, 196), \
        (im.getpixel((0, 3)), im.getpixel((5, 3)))

    ros = StubRos()
    f = MinimapFeed(ros, "/s")
    ros.cbs["/map"] = [f._on_map]
    f._on_map(msg)
    assert f.map_meta() == {"v": 1, "width": 3, "height": 2, "resolution": 0.5, "origin": [-1.0, -2.0]}
    png = f.png()
    f._on_map(grid(3, 2, [-1, 0, 100, 0, 0, 50]))     # 重新訂閱又收到同一張：版本不變、不重畫
    assert f.map_v == 1 and f.png() is png
    f._on_map(grid(3, 2, [-1, 0, 100, 0, 100, 50]))   # 換圖（例如換樓層）：版本 +1，網頁重新下載
    assert f.map_v == 2 and f.png() is not png
    print("  ✅ 地圖：OccupancyGrid 轉 PNG（上 = +y、三種顏色），同圖不換版本、換圖版本 +1；路線抽樣保留終點")


async def wait_for(cond, timeout=8.0):
    for _ in range(int(timeout / 0.05)):
        if cond():
            return True
        await asyncio.sleep(0.05)
    return cond()


async def test_with_fake(fake):
    from frontend.server import App
    fake.speed = 2.0
    a = App(SimpleNamespace(dry_run=True, url=URL))
    a.on_log = lambda *p: None
    sent = []
    a.hub.broadcast = lambda m: sent.append(m)
    mcfg = a.cfg["minimap"]
    be = Ros2Backend(url=URL)
    be.places = be.cfg["places"] = {"a": {"x": 3.0, "y": 0.0, "yaw": 0}, "b": {"x": 3.0, "y": 3.0, "yaw": 90}}
    be.cfg["bounds"] = {"x_min": -5.0, "x_max": 20.0, "y_min": -10.0, "y_max": 10.0}
    async with be:
        await asyncio.sleep(0.3)
        await be.start_cuvslam()
        await be.start_nvblox()
        a.be, a.online = be, True

        async def ticks(n=1):
            for _ in range(n):
                await a.minimap_tick(mcfg)
                await asyncio.sleep(0.05)

        def subs():
            return set().union(*fake.clients.values())

        await ticks(3)                                # 沒有瀏覽器：不訂、不推
        assert "/map" not in subs() and "/plan" not in subs() and not sent, (subs(), sent)

        a.hub.clients.add(object())                   # 開了網頁
        await ticks()
        assert await wait_for(lambda: a.minimap.map_msg is not None), "沒收到 /map"
        await ticks()
        last = sent[-1]
        assert last["type"] == "minimap" and last["map"]["width"] == 240 and last["pose"] is not None, last
        assert last["path"] is None, "還沒導航不該有路線"
        resp = await a.handle_minimap_png(None)
        assert Image.open(io.BytesIO(resp.body)).size == (480, 360)

        async def leg(place, gx, gy):
            nav = asyncio.ensure_future(be.navigate(place))
            seen = []
            while not nav.done():
                await ticks()
                if sent[-1]["path"]:
                    seen.append(sent[-1])
            await nav
            await ticks()
            assert seen, f"去 {place} 的路上沒看到路線"
            assert all(abs(s["goal"][0] - gx) < 0.01 and abs(s["goal"][1] - gy) < 0.01 for s in seen), \
                [s["goal"] for s in seen]
            assert sent[-1]["path"] is None and sent[-1]["goal"] is None, "到站了路線還在"
            return seen

        n_plans = len(fake.plans)
        await leg("a", 3.0, 0.0)
        await leg("b", 3.0, 3.0)                      # 第二站：只看到第二站的路線
        assert len(fake.plans) > n_plans
        assert fake.plans[-1][-1] == (3.0, 3.0)
        print("  ✅ 跟假車：開網頁才訂 /map、/plan；兩站導航每站各自出現路線，到站就消失（/plan 沒被清也一樣）")

        a.hub.clients.clear()                         # 網頁關掉
        await ticks()
        assert await wait_for(lambda: "/plan" not in subs() and "/map" not in subs()), subs()
        n = len(sent)
        await ticks(2)
        assert len(sent) == n
        a.hub.clients.add(object())                   # 再打開：地圖不用重抓，版本不變
        v = a.minimap.map_v
        await ticks(2)
        assert "/plan" in subs() and a.minimap.map_v == v and sent[-1]["map"]["v"] == v
        a.online = False                              # 離線：不推，換連線時重建
        await ticks()
        assert a.minimap is None
        print("  ✅ 網頁關掉就不收 /plan、/map，再打開不用重下載地圖；離線不推")


async def main():
    await unit_path_follows_goals()
    unit_thin_and_map()
    fake, server, task = await serve(PORT)
    try:
        await test_with_fake(fake)
    finally:
        task.cancel()
        server.close()
    print("全部通過")


if __name__ == "__main__":
    asyncio.run(main())
