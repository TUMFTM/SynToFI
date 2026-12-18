"""Apply the declared changes to a COPY of IGNNK's IGNNK_train.py, for the LargeST comparison.

Usage: python scripts/largest/apply_ignnk_deviations.py <IGNNK checkout dir>
(called by `scripts/largest/run_ignnk.sh` on a working copy; the `third_party/IGNNK` submodule stays
unchanged). Each edit is an exact string replacement that raises if its anchor is missing or not
unique, so a change upstream stops the run instead of being skipped. The `git diff` of the copy is the
record. Each edit leaves a `LargeST adaptation <n>` marker in the patched file; <n> numbers the list below.

  0. strip zero-width spaces that are a SyntaxError under Python 3.12 (encoding only).
  1. add args (--data_file/--dist_file/--test_file/--pred_file/--test_first/--n_test) + a `pems_sd`
     loader that reads the LargeST panel and distance list and builds the kernel EXACTLY as IGNNK's own
     `load_pems_data` does (`exp(-(d/std)^2)`, zeroed <0.1).
  2. held-out nodes  <- np.load(test_file)            — the frozen held-out set shared by all methods.
  3. temporal split  <- frozen 7/1/2 window           — train = all pre-test slots, test bounded to
     n_test (IGNNK has no validation set, so it trains on train+val, at most the information KITS uses).
  4. skip the per-epoch test_error eval               — compute only: IGNNK does no model selection
     (it trains a fixed max_iter and saves the final weights), and that eval never touches the
     weights, so the trained model is unchanged. IGNNK therefore has no validation/test leak.
  5. save held-out predictions for EVERY test slot (tiled windows + a final overlapping window
     for the remainder that IGNNK's `test_data.shape[0]//time_dim*time_dim` truncation would drop).
  6. seed python, numpy and torch from --seed, so every run is reproducible.
"""
import sys
from pathlib import Path


def sub(text: str, old: str, new: str, what: str) -> str:
    if old not in text:
        raise ValueError(f"anchor for '{what}' not found — IGNNK upstream changed; re-derive the edit")
    if text.count(old) != 1:
        raise ValueError(f"anchor for '{what}' is not unique ({text.count(old)}x)")
    return text.replace(old, new)


LOADER = '''def load_pems_sd_data(data_file, dist_file):
    """LargeST adaptation 1: LargeST panel and distance inputs, kernelised exactly as load_pems_data (exp(-(d/std)^2), <0.1->0)."""
    import numpy as _np, pandas as _pd
    X = _np.load(data_file).astype("float32")               # (n_nodes, n_time)
    n = X.shape[0]
    edges = _pd.read_csv(dist_file)
    dist_mx = _np.full((n, n), _np.inf, dtype="float32")
    for f_, t_, c_ in zip(edges["from"], edges["to"], edges["cost"]):
        dist_mx[int(f_), int(t_)] = float(c_)
    distances = dist_mx[~_np.isinf(dist_mx)].flatten()
    std = distances.std()
    adj = _np.exp(-_np.square(dist_mx / std))
    adj[adj < 0.1] = 0
    return adj.astype("float32"), X


'''

SAVE_FN = '''def save_predictions(STmodel, unknow_set, test_data, A_s, E_maxvalue, test_first, pred_file):
    """LargeST adaptation 5: save the model's imputation at the held-out nodes for EVERY test slot.

    IGNNK's own test_error only covers test_data.shape[0]//time_dim*time_dim slots (drops the
    remainder) and returns aggregates, not per-node values. We tile non-overlapping windows plus one
    final window ending at the last slot so every slot is covered, and dump preds at the unknown nodes.
    """
    import numpy as _np, torch as _torch
    unknow = sorted(set(int(u) for u in unknow_set))
    time_dim = STmodel.time_dimension
    T = test_data.shape[0]
    omask = _np.ones(test_data.shape); omask[test_data == 0] = 0
    inputs = (test_data * omask).astype("float32")
    missing = _np.ones(test_data.shape); missing[:, unknow] = 0
    o = _np.zeros((T, test_data.shape[1]), dtype="float32")
    A_q = _torch.from_numpy((calculate_random_walk_matrix(A_s).T).astype("float32"))
    A_h = _torch.from_numpy((calculate_random_walk_matrix(A_s.T).T).astype("float32"))
    starts = list(range(0, T - time_dim + 1, time_dim))
    if not starts or starts[-1] != T - time_dim:
        starts.append(max(0, T - time_dim))
    for s in starts:
        win = (inputs[s:s + time_dim, :] * missing[s:s + time_dim, :] / E_maxvalue)
        win = _torch.from_numpy(_np.expand_dims(win, 0).astype("float32"))
        imp = STmodel(win, A_q, A_h).data.numpy()[0]        # (time_dim, nodes)
        o[s:s + time_dim, :] = imp * E_maxvalue
    _np.savez(pred_file, pred=o[:, unknow].T,               # (n_held, n_test)
              test_pos=_np.array(unknow, dtype="int64"),
              t_idx=_np.arange(test_first, test_first + T, dtype="int64"))


'''


def patch(p: Path) -> None:
    t = p.read_text()

    # Change 0 — strip zero-width spaces (U+200B) on 12 blank lines: they are a SyntaxError under
    # Python 3.12 (the pinned source contains these characters). An encoding fix, not a method
    # change. utils.py / basic_structure.py are clean, so only this file needs it.
    if "​" not in t:
        raise ValueError("expected U+200B in IGNNK_train.py — upstream changed; re-check the encoding fix")
    t = t.replace("​", "")

    # Change 1a — new CLI args (before the parse return)
    t = sub(t,
            "    return parser.parse_known_args(args)[0]\n",
            "    parser.add_argument('--data_file', default='', type=str)   # LargeST adaptation 1\n"
            "    parser.add_argument('--dist_file', default='', type=str)\n"
            "    parser.add_argument('--test_file', default='', type=str)\n"
            "    parser.add_argument('--pred_file', default='', type=str)\n"
            "    parser.add_argument('--test_first', default=0, type=int)\n"
            "    parser.add_argument('--n_test', default=0, type=int)\n"
            "    parser.add_argument('--seed', default=0, type=int)\n"
            "    return parser.parse_known_args(args)[0]\n",
            "parse_args.args")

    # Change 1b — the pems_sd loader function, before load_data
    t = sub(t, "def load_data(dataset):\n", LOADER + "def load_data(dataset):\n", "loader.def")

    # Change 1c — the pems_sd branch in load_data
    t = sub(t,
            "    elif dataset == 'pems':\n        A,X = load_pems_data()\n    else:\n",
            "    elif dataset == 'pems':\n        A,X = load_pems_data()\n"
            "    elif dataset == 'pems_sd':\n"
            "        A,X = load_pems_sd_data(data_file, dist_file)  # LargeST adaptation 1\n    else:\n",
            "load_data.branch")

    # Change 3 — frozen 7/1/2 window
    t = sub(t,
            "    split_line1 = int(X.shape[1] * 0.7)\n"
            "    training_set = X[:,:split_line1].transpose()\n"
            "    test_set = X[:, split_line1:].transpose()       # split the training and test period\n",
            "    split_line1 = test_first  # LargeST adaptation 3: frozen 7/1/2 (train = all pre-test slots)\n"
            "    training_set = X[:,:split_line1].transpose()\n"
            "    test_set = X[:, split_line1:split_line1 + n_test].transpose()   # frozen test window\n",
            "load_data.split")

    # Change 2 — frozen held-out set
    t = sub(t,
            "    unknow_set = rand.choice(list(range(0,X.shape[0])),n_u,replace=False)\n",
            "    unknow_set = np.load(test_file).astype(int)  # LargeST adaptation 2: frozen held-out sensors\n",
            "load_data.unknow")

    # Change 1d + 6 — bind the new flags as module globals load_data reads (as n_u/dataset are), and seed
    t = sub(t,
            "    n_u = flags.n_u\n",
            "    n_u = flags.n_u\n"
            "    data_file = flags.data_file      # LargeST adaptation 1: globals load_data reads\n"
            "    dist_file = flags.dist_file\n"
            "    test_file = flags.test_file\n"
            "    pred_file = flags.pred_file\n"
            "    test_first = flags.test_first\n"
            "    n_test = flags.n_test\n"
            "    random.seed(flags.seed); np.random.seed(flags.seed); torch.manual_seed(flags.seed)"
            "  # LargeST adaptation 6: per-run reproducibility\n",
            "main.globals")

    # Change 4 — skip the per-epoch test_error (compute only; weights unaffected)
    t = sub(t,
            "        if not dataset == 'NREL':\n"
            "            MAE_t, RMSE_t, MAPE_t = test_error(STmodel, unknow_set, test_set, A, True)\n"
            "        else:\n"
            "            MAE_t, RMSE_t, MAPE_t = test_error(STmodel, unknow_set, test_set, A, False)\n"
            "        RMSE_list.append(RMSE_t)\n"
            "        MAE_list.append(MAE_t)\n"
            "        MAPE_list.append(MAPE_t)\n"
            "        print(epoch, MAE_t, RMSE_t, MAPE_t)\n",
            "        if epoch % 50 == 0:\n"
            "            print('epoch', epoch, flush=True)  # LargeST adaptation 4: skip per-epoch eval "
            "(weights unaffected; compute only)\n",
            "train.skip_eval")

    # Change 5a — the save_predictions function, before __main__
    t = sub(t, 'if __name__ == "__main__":\n', SAVE_FN + 'if __name__ == "__main__":\n', "save.def")

    # Change 5b — call save instead of plotting (RMSE_list is now empty, so plot_res would fail)
    t = sub(t,
            "    if to_plot:\n"
            "        plot_res(RMSE_list,dataset,training_set.shape[0]//(h * batch_size))\n",
            "    save_predictions(STmodel, unknow_set, test_set, A, E_maxvalue, test_first, pred_file)"
            "  # LargeST adaptation 5\n",
            "main.save_call")

    p.write_text(t)


def main() -> None:
    d = Path(sys.argv[1])
    patch(d / "IGNNK_train.py")
    print(f"applied the IGNNK changes to {d}")


if __name__ == "__main__":
    main()
