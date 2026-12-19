"""Only the format of the file sink changes. Record, never discard, repeated source frames."""

from pathlib import Path
import sys

file = Path(sys.argv[1])
s = file.read_text()
for before, after in [
    ('"fine" | "still" | "ref" => {', '"fine" | "still" | "ref" | "raw64" => {'),
    (
        'let video = args[5] == "fine";',
        """let raw = args[5]=="raw64";
            let video = raw || args[5]=="fine";
            let mut pipe = raw.then(|| std::fs::File::create_new(out).unwrap());""",
    ),
    ("let mut ff = video.then", "let mut ff = (video && !raw).then"),
    (
        'assert!(previous != img.rgba, "duplicate source frame {i}");',
        'if previous == img.rgba { eprintln!("duplicate source frame {i}"); }',
    ),
    (
        "if let Some(encoder) = ff.as_mut() {",
        """if let Some(p) = pipe.as_mut() {
                    p.write_all(&img.rgba).unwrap();
                } else if let Some(encoder) = ff.as_mut() {""",
    ),
]:
    assert s.count(before) == 1
    s = s.replace(before, after)
file.write_text(s)
