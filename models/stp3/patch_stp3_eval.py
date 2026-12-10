"""Creates ST-P3/evaluate_dump.py from evaluate.py with these additions:
  --version  (e.g. mini for the smoke test; ST-P3 builds 'v1.0-<version>', so pass 'mini' or 'trainval')
  --dump     raw dump (.npz): tokens, pred (N,6,2), stp3_gt (N,6,2), in ST-P3's own axis convention.
Then run shared-eval/convert_stp3_dump.py to get the shared format.
Usage: python patch_stp3_eval.py /path/to/ST-P3
"""
import sys, pathlib
root = pathlib.Path(sys.argv[1]); src = (root / "evaluate.py").read_text()

def sub(s, old, new):
    assert s.count(old) == 1, f"anchor not found exactly once: {old!r}"
    return s.replace(old, new)

src = sub(src, "def eval(checkpoint_path, dataroot):", "def eval(checkpoint_path, dataroot, version=None, dump=None):\n    dumped = {'tokens': [], 'pred': [], 'gt': []}")
src = sub(src, "    cfg.LIFT.GT_DEPTH = False\n", "    cfg.LIFT.GT_DEPTH = False\n    if version: cfg.DATASET.VERSION = version\n")
src = sub(src, "            occupancy = torch.logical_or(labels['segmentation'][:, n_present:].squeeze(2),",
"""            ind = batch['indices']
            cur = int(ind[n_present - 1][0]) if isinstance(ind, (list, tuple)) else int(torch.as_tensor(ind)[0, n_present - 1])
            dumped['tokens'].append(valdata.ixes[cur]['token'])
            dumped['pred'].append(final_traj[:, :, :2].detach().cpu().numpy())
            dumped['gt'].append(labels['gt_trajectory'][:, 1:, :2].detach().cpu().numpy())
            occupancy = torch.logical_or(labels['segmentation'][:, n_present:].squeeze(2),""")
src = sub(src, "    for key, value in results.items():\n        print(f'{key} : {value.item()}')",
          "    for key, value in results.items():\n        print(f'{key} : {value.item()}')\n    if dump:\n        np.savez(dump, tokens=np.array(dumped['tokens']), pred=np.concatenate(dumped['pred']), stp3_gt=np.concatenate(dumped['gt']))\n        print('saved raw trajectories to', dump)")
src = sub(src, "    parser.add_argument('--dataroot', default=None, type=str)\n",
          "    parser.add_argument('--dataroot', default=None, type=str)\n    parser.add_argument('--version', default=None, type=str)\n    parser.add_argument('--dump', default=None, type=str)\n")
src = sub(src, "    eval(args.checkpoint, args.dataroot)", "    eval(args.checkpoint, args.dataroot, args.version, args.dump)")
(root / "evaluate_dump.py").write_text(src); print("wrote", root / "evaluate_dump.py")
