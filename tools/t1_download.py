"""Download source videos listed in data/sources.csv (videos are NOT committed to git).

yt-dlp needs a JavaScript runtime for YouTube; we use the Node binary bundled with the
`nodejs-wheel-binaries` package. If yt-dlp still fails we fall back to pytubefix (the course's downloader).
"""
import csv, os, sys, glob, shutil, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VIDEO_DIR = Path(os.environ.get("KIOSK_VIDEO_DIR", ROOT / "videos"))  # repo-relative default; override with env var
VIDEO_DIR.mkdir(parents=True, exist_ok=True)


def node_path():
    p = shutil.which("node")
    if p:
        return p
    try:
        import nodejs_wheel
        hits = glob.glob(os.path.join(os.path.dirname(nodejs_wheel.__file__), "**", "node.exe"), recursive=True)
        if hits:
            return hits[0]
    except ImportError:
        pass
    return None


def via_ytdlp(url, out):
    # video only: audio is not needed for pose estimation, and no ffmpeg merge step is required
    node = node_path()
    cmd = [sys.executable, "-m", "yt_dlp", "-q", "--no-warnings",
           "-f", "bv*[height<=720][ext=mp4]/bv*[height<=720]/b[height<=720]/bv*/b", "-o", str(out), url]
    if node:
        cmd[3:3] = ["--js-runtimes", f"node:{node}", "--remote-components", "ejs:github"]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return out.exists(), (r.stderr or "")[-300:]


def via_pytubefix(url, out):
    from pytubefix import YouTube
    yt = YouTube(url)
    st = (yt.streams.filter(progressive=True, file_extension="mp4").order_by("resolution").desc().first()
          or yt.streams.filter(only_video=True, file_extension="mp4", res="720p").first()
          or yt.streams.filter(only_video=True, file_extension="mp4").order_by("resolution").desc().first())
    st.download(output_path=str(out.parent), filename=out.name)
    return out.exists()


def main():
    print("node:", node_path())
    rows = list(csv.DictReader(open(ROOT / "data" / "sources.csv", encoding="utf-8")))
    for r in rows:
        out = VIDEO_DIR / f"{r['vid']}.mp4"
        if out.exists():
            print("exists", r["vid"]); continue
        ok, err = via_ytdlp(r["url"], out)
        if not ok:
            try:
                ok = via_pytubefix(r["url"], out)
                print("ok(pytubefix)" if ok else "FAIL", r["vid"])
            except Exception as e:
                print("FAIL", r["vid"], "| yt-dlp:", err.replace("\n", " ")[:200], "| pytubefix:", repr(e)[:150])
        else:
            print("ok", r["vid"])


if __name__ == "__main__":
    main()
