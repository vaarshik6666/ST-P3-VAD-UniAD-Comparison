import sys
import mmcv

def inspect_value(name, value, indent=""):
    print(f"\n{indent}{name}")
    print(f"{indent}  Type: {type(value).__name__}")

    if hasattr(value, "shape"):
        print(f"{indent}  Shape: {tuple(value.shape)}")
        print(f"{indent}  Dtype: {getattr(value, 'dtype', 'unknown')}")

    elif isinstance(value, dict):
        print(f"{indent}  Keys: {list(value.keys())}")
        for key, item in value.items():
            inspect_value(key, item, indent + "    ")

    elif isinstance(value, (list, tuple)):
        print(f"{indent}  Length: {len(value)}")
        if len(value) > 0:
            inspect_value("First element", value[0], indent + "    ")

    elif isinstance(value, (str, int, float, bool)):
        print(f"{indent}  Value: {value}")

def main():
    if len(sys.argv) != 2:
        print("Usage: python inspect_detection_structure.py PATH_TO_PICKLE")
        sys.exit(1)

    path = sys.argv[1]

    print("=" * 65)
    print("UNIAD DETECTION OUTPUT STRUCTURE INSPECTION")
    print("=" * 65)
    print("File:", path)
    print("\nLoading pickle. This may take a little time...")

    out = mmcv.load(path)

    print("\nLoaded successfully.")
    print("Top-level type:", type(out).__name__)

    if not isinstance(out, dict):
        print("ERROR: Expected a dictionary at the top level.")
        return

    print("Top-level keys:", list(out.keys()))

    if "bbox_results" not in out:
        print("\nERROR: bbox_results is not present.")
        print("Available keys:", list(out.keys()))
        return

    br = out["bbox_results"]

    print("\nNumber of bbox result records:", len(br))

    if len(br) == 0:
        print("ERROR: bbox_results is empty.")
        return

    # Inspect the first record.
    print("\n" + "=" * 65)
    print("FIRST RECORD")
    print("=" * 65)

    first = br[0]
    inspect_value("Record 0", first)

    # Check a few records to see whether the structure is consistent.
    print("\n" + "=" * 65)
    print("STRUCTURE CHECK ACROSS RECORDS")
    print("=" * 65)

    for index in [0, min(1, len(br)-1), min(10, len(br)-1),
                  min(100, len(br)-1), len(br)-1]:
        record = br[index]
        print(f"\nRecord {index}: type={type(record).__name__}")

        if isinstance(record, dict):
            print("Keys:", list(record.keys()))

            for key in record:
                value = record[key]
                print(
                    f"  {key}: type={type(value).__name__}, "
                    f"shape={getattr(value, 'shape', None)}"
                )

    print("\n" + "=" * 65)
    print("INSPECTION COMPLETE")
    print("=" * 65)
    print("No original data was modified.")

if __name__ == "__main__":
    main()
