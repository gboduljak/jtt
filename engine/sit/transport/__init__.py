from .transport import ModelType, PathType, Sampler, Transport, WeightType


def create_transport(
    path_type='Linear',
    prediction="velocity",
    loss_weight=None,
    train_eps=None,
    sample_eps=None,
    t_sampling="logit-normal",
    t_logit_mean=0.0,
    t_logit_std=1.0,
    t_shift=1.0,
    p_complete_noise=0.0,
    loss_norm="l2",
    t_eps=0.05,
):
    if prediction == "noise":
        model_type = ModelType.NOISE
    elif prediction == "score":
        model_type = ModelType.SCORE
    elif prediction == "data":
        model_type = ModelType.DATA
    else:
        model_type = ModelType.VELOCITY

    if loss_weight == "velocity":
        loss_type = WeightType.VELOCITY
    elif loss_weight == "likelihood":
        loss_type = WeightType.LIKELIHOOD
    else:
        loss_type = WeightType.NONE

    path_choice = {
        "Linear": PathType.LINEAR,
        "GVP": PathType.GVP,
        "VP": PathType.VP,
    }

    path_type = path_choice[path_type]

    if train_eps is None or sample_eps is None:
        if (path_type in [PathType.VP]):
            train_eps_new = 1e-5 if train_eps is None else train_eps
            sample_eps_new = 1e-3 if train_eps is None else sample_eps
            train_eps, sample_eps = train_eps_new, sample_eps_new
        elif (path_type in [PathType.GVP, PathType.LINEAR] and model_type != ModelType.VELOCITY):
            train_eps_new = 1e-3 if train_eps is None else train_eps
            sample_eps_new = 1e-3 if train_eps is None else sample_eps
            train_eps, sample_eps = train_eps_new, sample_eps_new
        else:  # velocity & [GVP, LINEAR] is stable everywhere
            train_eps = 0
            sample_eps = 0

    # create flow state
    state = Transport(
        model_type=model_type,
        path_type=path_type,
        loss_type=loss_type,
        train_eps=train_eps,
        sample_eps=sample_eps,
        t_sampling=t_sampling,
        t_logit_mean=t_logit_mean,
        t_logit_std=t_logit_std,
        t_shift=t_shift,
        p_complete_noise=p_complete_noise,
        loss_norm=loss_norm,
        t_eps=t_eps,
    )

    return state
