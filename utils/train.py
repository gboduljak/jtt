def none_or_str(value):
    if value == 'None':
        return None
    return value


TIME_SAMPLING_DEFAULT = dict(
    t_sampling="logit-normal",
    t_logit_mean=0.0,
    t_logit_std=1.0,
    t_shift=1.0,
    p_complete_noise=0.0,
)
P_COMPLETE_NOISE_MAMMALMOTION = 0.1


def time_sampling_defaults(dataset):
    if dataset == "mammalmotion":
        return dict(TIME_SAMPLING_DEFAULT, p_complete_noise=P_COMPLETE_NOISE_MAMMALMOTION)
    return dict(TIME_SAMPLING_DEFAULT)


STUDY_TIME_SAMPLING = {"logit_normal": "logit-normal", "uniform": "uniform-cpu"}


def study_time_sampling(kind="logit_normal", mu=0.0, sigma=1.0):
    return dict(t_sampling=STUDY_TIME_SAMPLING[kind], t_logit_mean=0.0 - mu, t_logit_std=sigma)


def checkpoint_time_sampling(ckpt_args):
    study = {}
    if hasattr(ckpt_args, "time_sampling"):
        study = study_time_sampling(ckpt_args.time_sampling, ckpt_args.time_mu, ckpt_args.time_sigma)
    return {key: study.get(key, getattr(ckpt_args, key, default))
            for key, default in TIME_SAMPLING_DEFAULT.items()}


def resolve_time_sampling(args, ckpt_args=None):
    for key, default in time_sampling_defaults(args.dataset).items():
        if getattr(args, key) is not None:
            continue
        if ckpt_args is None:
            setattr(args, key, default)
        else:
            setattr(args, key, checkpoint_time_sampling(ckpt_args)[key])


def time_sampling_tag(args):
    base = args.t_sampling if args.t_sampling.startswith("uniform") else f"ln{args.t_logit_mean:g}_{args.t_logit_std:g}"
    return f"{base}-shift{args.t_shift:g}-pn{args.p_complete_noise:g}"


def parse_transport_args(parser):
    group = parser.add_argument_group("Transport arguments")
    group.add_argument("--path-type", type=str,
                       default="Linear", choices=["Linear", "GVP", "VP"])
    group.add_argument("--prediction", type=str, default="velocity",
                       choices=["velocity", "score", "noise", "data"])
    group.add_argument("--loss-weight", type=none_or_str,
                       default=None, choices=[None, "velocity", "likelihood"])
    group.add_argument("--loss-norm", type=str, default="l2", choices=["l2", "l1"],
                       help="Squared (l2) or absolute (l1) error")
    group.add_argument("--t-eps", type=float, default=0.05,
                       help="--loss-weight velocity: clamp of 1 - t (--prediction data) or of t (--prediction "
                            "noise) where the loss converts the prediction to a velocity")
    group.add_argument("--sample-eps", type=float)
    group.add_argument("--train-eps", type=float)
    d = TIME_SAMPLING_DEFAULT
    group.add_argument("--t-sampling", type=str, default=None, choices=["logit-normal", "uniform", "uniform-cpu"],
                       help=f"Distribution of training times (default {d['t_sampling']}). uniform: U[0, 1] "
                            f"drawn on the device. uniform-cpu: uniform on the training interval of the "
                            f"transport, drawn with the CPU generator")
    group.add_argument("--t-logit-mean", type=float, default=None,
                       help=f"Location m of the logit-normal; m > 0 puts more of training at high noise "
                            f"(default {d['t_logit_mean']})")
    group.add_argument("--t-logit-std", type=float, default=None,
                       help=f"Scale s of the logit-normal (default {d['t_logit_std']})")
    group.add_argument("--t-shift", type=float, default=None,
                       help=f"Timestep shift alpha applied to the drawn time; alpha > 1 shifts towards "
                            f"noise (default {d['t_shift']}, no shift)")
    group.add_argument("--p-complete-noise", type=float, default=None,
                       help=f"Probability of training on pure noise (t = 0), the input of the first "
                            f"sampling step (default {P_COMPLETE_NOISE_MAMMALMOTION} for --dataset "
                            f"mammalmotion, {d['p_complete_noise']} otherwise)")


def parse_ode_args(parser):
    group = parser.add_argument_group("ODE arguments")
    group.add_argument("--sampling-method", type=str, default="dopri5",
                       help="blackbox ODE solver methods; for full list check https://github.com/rtqichen/torchdiffeq")
    group.add_argument("--atol", type=float, default=1e-6,
                       help="Absolute tolerance")
    group.add_argument("--rtol", type=float, default=1e-3,
                       help="Relative tolerance")
    group.add_argument("--reverse", action="store_true")
    group.add_argument("--likelihood", action="store_true")


def parse_sde_args(parser):
    group = parser.add_argument_group("SDE arguments")
    group.add_argument("--sampling-method", type=str,
                       default="Euler", choices=["Euler", "Heun"])
    group.add_argument("--diffusion-form", type=str, default="sigma",
                       choices=["constant", "SBDM", "sigma", "linear",
                                "decreasing", "increasing-decreasing"],
                       help="form of diffusion coefficient in the SDE")
    group.add_argument("--diffusion-norm", type=float, default=1.0)
    group.add_argument("--last-step", type=none_or_str, default="Mean", choices=[None, "Mean", "Tweedie", "Euler"],
                       help="form of last step taken in the SDE")
    group.add_argument("--last-step-size", type=float, default=0.04,
                       help="size of the last step taken")
