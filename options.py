"""Shared Calgary data and model options."""

from polybuilding.dataset.plane_priors import CALGARY_DATA_DIR


def add_data_args(parser):
    parser.add_argument("--data_dir", default=str(CALGARY_DATA_DIR), help="Prepared Calgary NPZ splits")
    parser.add_argument("--plane_prior_dir", help="Plane priors (default DATA_DIR/plane_priors)")
    parser.add_argument("--data_n_max_lines", default=300, type=int)
    parser.add_argument("--n_min_lines", default=4, type=int)
    parser.add_argument("--max_face_vertices", default=50, type=int)
    parser.add_argument("--no_aug", action="store_true")
    parser.add_argument("--shift_scale", default=0.1, type=float)


def add_model_args(parser):
    parser.add_argument("--llm", help="Optional OPT config directory or model ID")
    parser.add_argument("--n_discrete_size", default=128, type=int)
    parser.add_argument("--n_max_lines", default=300, type=int)
    parser.add_argument("--gen_n_max_lines", default=300, type=int)
    parser.add_argument("--max_ref", default=50, type=int)
    parser.add_argument("--max_vertices", default=400, type=int)
    parser.add_argument("--max_seq_ratio", default=0.70, type=float)
    parser.add_argument("--num_plane_queries", default=40, type=int)
    parser.add_argument("--num_bidi_rounds", default=2, type=int)
    parser.add_argument("--num_beams", default=1, type=int)
