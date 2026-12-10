#!/bin/bash
#SBATCH --job-name=fetch_val
#SBATCH --account=rob535_navarch565_f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=%x_%j.out
source "$SLURM_SUBMIT_DIR/common.sh"
module load python3.10-anaconda/2023.03
export PATH="$ENV/bin:$PATH"
export PYTHONUNBUFFERED=1
DL="$PROJ/downloads"; mkdir -p "$DL"; cd "$DL"
LIST="$PROJ/val_files.txt"
mapfile -t URLS < <(grep -v '^[[:space:]]*#' "$SLURM_SUBMIT_DIR/urls.txt" | grep -v '^[[:space:]]*$')
if [ "${#URLS[@]}" -ne 11 ]; then echo "urls.txt must contain exactly 11 links (metadata + 10 blobs), found ${#URLS[@]}"; exit 1; fi

if [ ! -d "$DATA/v1.0-trainval" ]; then
  curl -L -C - --fail --retry 5 -o meta.tgz "${URLS[0]}"
  tar -xzf meta.tgz -C "$DATA"
  rm -f meta.tgz
fi
ls "$DATA/v1.0-trainval" | head -3

if [ ! -s "$LIST" ]; then
  python "$SLURM_SUBMIT_DIR/make_val_list.py" --dataroot "$DATA" --out "$LIST"
fi

for i in 1 2 3 4 5 6 7 8 9 10; do
  if [ -f "$DL/done_part$i" ]; then echo "part $i already done"; continue; fi
  echo "=== part $i: downloading $(date)"
  curl -L -C - --fail --retry 5 -o "part$i.tgz" "${URLS[$i]}"
  first=$(tar -tzf "part$i.tgz" 2>/dev/null | head -1)
  echo "first archive entry: $first"
  if [[ "$first" == ./* ]]; then sed 's|^|./|' "$LIST" > "$DL/list_part.txt"; else cp "$LIST" "$DL/list_part.txt"; fi
  echo "=== part $i: extracting val camera keyframes $(date)"
  tar -xzf "part$i.tgz" -C "$DATA" -T "$DL/list_part.txt" 2>/dev/null || true
  rm -f "part$i.tgz" "$DL/list_part.txt"
  touch "$DL/done_part$i"
done

missing=0
while read -r f; do [ -f "$DATA/$f" ] || missing=$((missing+1)); done < "$LIST"
echo "expected files: $(wc -l < "$LIST"), missing: $missing"

if [ "$missing" -ne 0 ]; then
  echo "Validation files missing; inspect downloads and clear affected done_part markers before retrying." >&2
  exit 1
fi
