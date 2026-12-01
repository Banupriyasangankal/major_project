from pathlib import Path
import shutil

root = Path.cwd()
demo = root / "demo"
demo.mkdir(exist_ok=True)

wanted = """
01_10072023_mp4-31_jpg.rf.50a601e8244c17df1677a7147661f630
1_12-06-2023_mp4-44_jpg.rf.e076012f4d9acb86e05256b19f4c88ef
02_10072023_mp4-37_jpg.rf.a2c89b6cc34b2e052d42054f96487f95
03_13-06-2023_mp4-7_jpg.rf.bdfec9c61f63e0f9a9f6278e5f741de9
03_13-06-2023_mp4-19_jpg.rf.8f0041cc74695ab0784332664fe88a43
03_13-06-2023_mp4-29_jpg.rf.d71a64ee8888e4c6236aa8e9a07f0192.jpg
03_13-06-2023_mp4-55_jpg.rf.5160b62266c355721113882337173993.jpg
04_13-06-2023_mp4-37_jpg.rf.1c98e9b685020aca39fc774d4be46ce6.jpg
04_13-06-2023_mp4-49_jpg.rf.cc4579002809a9f48a6ca70fa4fbcb5f.jpg
05_13-06-2023_mp4-4_jpg.rf.bac3323f258acb9b9b4b7db65eb9fffe.jpg
08_13-06-2023_mp4-1_jpg.rf.aef02022baee9cdfcebde0a28bd8ada4.jpg
09_13-06-2023_mp4-5_jpg.rf.a32e9ab682814ef4a58059effe2f704e.jpg
17_13-06-2023_mp4-2_jpg.rf.7c597dcbaab197af7de23adc8d3d6671.jpg
29_13-06-2023_mp4-35_jpg.rf.9d3c73a61af205403a6d51879fe963f2.jpg
18_13-06-2023_mp4-3_jpg.rf.e4afeff3a3c7cd76c39cac77a827871e.jpg
32_13-06-2023_mp4-42_jpg.rf.3e685d528cdf5faf749a25315b45bb04.jpg
44_13-06-2023_mp4-40_jpg.rf.a75c55c0ff15207dbccd48462cf3e322.jpg
24_13-06-2023_mp4-29_jpg.rf.ffef156a526bd14df423ebbaa227d526.jpg
40_12-06-2023_mp4-20_jpg.rf.22cbb5faa3ff398343d731f6b6603fdd.jpg
01_10072023_mp4-11_jpg.rf.5ae78671bcdf0e933085c62c6d6191af.jpg
61_10-07-2023_mp4-29_jpg.rf.e3f5472ede55a7c0a4f5caf45d77f942.jpg
16_13-06-2023_mp4-28_jpg.rf.58e4713292ca6f6ebe910fdf2271ab28.jpg
71_10-07-2023.mp4
72_10-07-2023.mp4
217_10-07-2023.mp4
118_10-07-2023.mp4
183_10-07-2023.mp4
207_10-07-2023.mp4
06_10072023.mp4
105_10-07-2023.mp4
65_10-07-2023.mp4
""".strip().splitlines()

excluded = {".git", "node_modules", ".venv", "__pycache__", "demo"}

files = [
    p for p in root.rglob("*")
    if p.is_file()
    and not any(part in excluded for part in p.relative_to(root).parts)
]

copied = 0
missing = []

for name in wanted:
    matches = [
        p for p in files
        if p.name == name or (not Path(name).suffix and p.stem == name)
    ]

    if matches:
        source = matches[0]
        destination = demo / source.name

        if not destination.exists():
            shutil.copy2(source, destination)

        print("COPIED:", source.name)
        copied += 1
    else:
        print("NOT FOUND:", name)
        missing.append(name)

print(f"\nCopied/found: {copied} of {len(wanted)}")
print(f"Missing: {len(missing)}")
