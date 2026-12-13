#!/bin/bash
# Are a chunk-1 sample's frames with "context 0" byte-identical to its frames with "context full"?
cd ~/d1/eval/frames || exit 1
for scene in heldout stonehenge; do
  same=0; diff=0; evals=0
  for e in *_$scene; do
    for d in "$e"/*_c1_0; do
      [ -d "$d" ] || continue
      f="${d%_0}_full"
      [ -d "$f" ] || continue
      evals=$((evals + 1))
      if cmp -s "$d/zero.jpg" "$f/zero.jpg" && cmp -s "$d/own.jpg" "$f/own.jpg" && cmp -s "$d/wall.jpg" "$f/wall.jpg"; then
        same=$((same + 1))
      else
        diff=$((diff + 1)); echo "DIFF $d"
      fi
    done
  done
  echo "$scene chunk-1 samples: identical $same, different $diff"
done
# and chunk-11 samples on the wall, for contrast
same=0; diff=0
for e in *_heldout; do
  for d in "$e"/*_c11_0; do
    [ -d "$d" ] || continue
    f="${d%_0}_full"
    [ -d "$f" ] || continue
    if cmp -s "$d/zero.jpg" "$f/zero.jpg" && cmp -s "$d/wall.jpg" "$f/wall.jpg"; then same=$((same + 1)); else diff=$((diff + 1)); fi
  done
done
echo "heldout chunk-11 samples: identical $same, different $diff"
ls -d *_heldout/* | sed 's/.*_c\([0-9]*\)_.*/c\1/' | sort | uniq -c | tr '\n' ' '; echo
ls -d *_stonehenge/* | sed 's/.*_c\([0-9]*\)_.*/c\1/' | sort | uniq -c | tr '\n' ' '; echo
