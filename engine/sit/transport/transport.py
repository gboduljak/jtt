import enum
import logging

import numpy as np
import torch as th

from . import path
from .integrators import ode, sde
from .utils import masked_mean_flat


class ModelType(enum.Enum):
    """
    Which type of output the model predicts.
    """

    NOISE = enum.auto()  # the model predicts epsilon
    SCORE = enum.auto()  # the model predicts \nabla \log p(x)
    VELOCITY = enum.auto()  # the model predicts v(x)
    DATA = enum.auto()  # the model predicts x1


class PathType(enum.Enum):
    """
    Which type of path to use.
    """

    LINEAR = enum.auto()
    GVP = enum.auto()
    VP = enum.auto()


class WeightType(enum.Enum):
    """
    Which type of weighting to use.
    """

    NONE = enum.auto()
    VELOCITY = enum.auto()
    LIKELIHOOD = enum.auto()


class Transport:

    def __init__(
        self,
        *,
        model_type,
        path_type,
        loss_type,
        train_eps,
        sample_eps,
        t_sampling="logit-normal",
        t_logit_mean=0.0,
        t_logit_std=1.0,
        t_shift=1.0,
        p_complete_noise=0.0,
        loss_norm="l2",
        t_eps=0.05,
    ):
        path_options = {
            PathType.LINEAR: path.ICPlan,
            PathType.GVP: path.GVPCPlan,
            PathType.VP: path.VPCPlan,
        }

        self.loss_type = loss_type
        self.model_type = model_type
        self.path_sampler = path_options[path_type]()
        self.train_eps = train_eps
        self.sample_eps = sample_eps
        assert t_sampling in ("logit-normal", "uniform", "uniform-cpu"), t_sampling
        assert t_logit_std > 0 and t_shift > 0 and 0.0 <= p_complete_noise <= 1.0
        assert p_complete_noise == 0 or model_type in (ModelType.VELOCITY, ModelType.DATA), \
            "t = 0 is singular for noise and score prediction"
        self.t_sampling = t_sampling
        self.t_logit_mean = t_logit_mean
        self.t_logit_std = t_logit_std
        self.t_shift = t_shift
        self.p_complete_noise = p_complete_noise
        assert loss_norm in ("l2", "l1"), loss_norm
        self.loss_norm = loss_norm
        self.t_eps = t_eps
        self.sample_t_eps = 0.0

    def prior_logp(self, z):
        '''
            Standard multivariate normal prior
            Assume z is batched
        '''
        shape = th.tensor(z.size())
        N = th.prod(shape[1:])
        def _fn(x): return -N / 2. * np.log(2 * np.pi) - th.sum(x ** 2) / 2.
        return th.vmap(_fn)(z)

    def check_interval(
        self,
        train_eps,
        sample_eps,
        *,
        diffusion_form="SBDM",
        sde=False,
        reverse=False,
        eval=False,
        last_step_size=0.0,
    ):
        t0 = 0
        t1 = 1
        eps = train_eps if not eval else sample_eps
        if (type(self.path_sampler) in [path.VPCPlan]):

            t1 = 1 - eps if (not sde or last_step_size ==
                             0) else 1 - last_step_size

        elif (type(self.path_sampler) in [path.ICPlan, path.GVPCPlan]) \
                and (self.model_type != ModelType.VELOCITY or sde):  # avoid numerical issue by taking a first semi-implicit step

            t0 = eps if (
                diffusion_form == "SBDM" and sde) or self.model_type != ModelType.VELOCITY else 0
            t1 = 1 - eps if (not sde or last_step_size ==
                             0) else 1 - last_step_size

        if reverse:
            t0, t1 = 1 - t0, 1 - t1

        return t0, t1

    def sample_t(self, n: int, device=None):
        if self.t_sampling == "uniform":
            t = th.rand((n, ), device=device)
        elif self.t_sampling == "uniform-cpu":
            t0, t1 = self.check_interval(self.train_eps, self.sample_eps)
            t = th.rand((n, )) * (t1 - t0) + t0
            t = t.to(device=device)
        else:
            z = th.randn((n, ), device=device)
            t = th.sigmoid(self.t_logit_std * z - self.t_logit_mean)
        if self.t_shift != 1.0:
            t = t / (t + self.t_shift * (1 - t))
        if self.p_complete_noise > 0:
            complete = th.rand((n, ), device=device) < self.p_complete_noise
            t = th.where(complete, th.zeros_like(t), t)
        return t

    def sample(self, x1):
        """Sampling x0 & t based on shape of x1 (if needed)
          Args:
            x1 - data point; [batch, *dim]
        """

        x0 = th.randn_like(x1)
        t = self.sample_t(x0.shape[0], x1.device)
        return t, x0, x1

    def velocity_from_data(self, x1, xt, t, t_eps=0.0):
        t = path.expand_t_like_x(t, xt)
        alpha, d_alpha = self.path_sampler.compute_alpha_t(t)
        sigma, d_sigma = self.path_sampler.compute_sigma_t(t)
        ratio = d_sigma / sigma.clamp(min=t_eps)
        return ratio * xt + (d_alpha - alpha * ratio) * x1

    def velocity_from_noise(self, x0, xt, t, t_eps=0.0):
        t = path.expand_t_like_x(t, xt)
        alpha, d_alpha = self.path_sampler.compute_alpha_t(t)
        sigma, d_sigma = self.path_sampler.compute_sigma_t(t)
        ratio = d_alpha / alpha.clamp(min=t_eps)
        return ratio * xt + (d_sigma - sigma * ratio) * x0

    def training_losses(
        self,
        model,
        x1,
        model_kwargs=None,
        sample=None,
        mask=None,
        loss_transform=None,
    ):
        if model_kwargs == None:
            model_kwargs = {}
        if sample is None:
            sample = self.sample
        if mask is None:
            mask = th.ones_like(x1)

        t, x0, x1 = sample(x1)
        t, xt, ut = self.path_sampler.plan(t, x0, x1)
        xt = th.where(mask.bool(), xt, x1)  # if mask is 1, that is noisy point
        model_output = model(xt, t, **model_kwargs)
        B, *_, C = xt.shape
        assert model_output.size() == (B, *xt.size()[1:-1], C)

        terms = {}
        terms['pred'] = model_output
        terms['target'] = ut
        norm = th.abs if self.loss_norm == "l1" else th.square
        if self.model_type == ModelType.VELOCITY:
            if loss_transform is None:
                terms['loss'] = masked_mean_flat(norm(model_output - ut), mask)
            else:
                terms['loss'] = masked_mean_flat(norm(loss_transform(model_output - ut)), mask)
        elif self.model_type == ModelType.DATA:
            assert self.loss_type in [WeightType.NONE, WeightType.VELOCITY]
            if self.loss_type == WeightType.VELOCITY:
                terms['pred'] = self.velocity_from_data(model_output, xt, t, self.t_eps)
                terms['target'] = self.velocity_from_data(x1, xt, t, self.t_eps)
                error = terms['pred'] - terms['target']
            else:
                assert loss_transform is None, "the loss space is a space of velocities"
                terms['target'] = x1
                error = model_output - x1
            if loss_transform is not None:
                error = loss_transform(error)
            terms['loss'] = masked_mean_flat(norm(error), mask)
        elif self.model_type == ModelType.NOISE and self.loss_type in [WeightType.NONE, WeightType.VELOCITY]:
            assert self.loss_norm == "l2", "noise and score models are trained with l2"
            terms['pred'] = self.velocity_from_noise(model_output, xt, t, self.t_eps)
            terms['target'] = self.velocity_from_noise(x0, xt, t, self.t_eps)
            if self.loss_type == WeightType.VELOCITY:
                error = terms['pred'] - terms['target']
            else:
                error = model_output - x0
            if loss_transform is not None:
                error = loss_transform(error)
            terms['loss'] = masked_mean_flat(norm(error), mask)
        else:
            assert loss_transform is None, "a loss space needs a velocity, data or noise model"
            assert self.loss_norm == "l2", "noise and score models are trained with l2"
            _, drift_var = self.path_sampler.compute_drift(xt, t)
            sigma_t, _ = self.path_sampler.compute_sigma_t(
                path.expand_t_like_x(t, xt))
            if self.loss_type in [WeightType.VELOCITY]:
                weight = (drift_var / sigma_t) ** 2
            elif self.loss_type in [WeightType.LIKELIHOOD]:
                weight = drift_var / (sigma_t ** 2)
            elif self.loss_type in [WeightType.NONE]:
                weight = 1
            else:
                raise NotImplementedError()

            if self.model_type == ModelType.NOISE:
                terms['loss'] = masked_mean_flat(
                    weight * ((model_output - x0) ** 2), mask)
            else:
                terms['loss'] = masked_mean_flat(
                    weight * ((model_output * sigma_t + x0) ** 2),
                    mask
                )

        return terms

    def get_drift(
        self
    ):
        """member function for obtaining the drift of the probability flow ODE"""
        def score_ode(x, t, model, **model_kwargs):
            drift_mean, drift_var = self.path_sampler.compute_drift(x, t)
            model_output = model(x, t, **model_kwargs)
            # by change of variable
            return (-drift_mean + drift_var * model_output)

        def noise_ode(x, t, model, denoising_mask, **model_kwargs):
            model_output = denoising_mask * model(x, t, **model_kwargs)
            return self.velocity_from_noise(model_output, x, t, self.sample_t_eps)

        def velocity_ode(x, t, model, denoising_mask, **model_kwargs):
            model_output = denoising_mask * model(x, t, **model_kwargs)
            return model_output

        def data_ode(x, t, model, denoising_mask, **model_kwargs):
            model_output = (
                denoising_mask * model(x, t, **model_kwargs)
            )
            return self.velocity_from_data(model_output, x, t)

        if self.model_type == ModelType.NOISE:
            drift_fn = noise_ode
        elif self.model_type == ModelType.SCORE:
            drift_fn = score_ode
        elif self.model_type == ModelType.DATA:
            drift_fn = data_ode
        else:
            drift_fn = velocity_ode

        def body_fn(x, t, model, denoising_mask, **model_kwargs):
            model_output = drift_fn(
                x, t, model, denoising_mask, **model_kwargs)
            assert model_output.shape == x.shape, "Output shape from ODE solver must match input shape"
            return model_output

        return body_fn

    def get_score(
        self,
    ):
        """member function for obtaining score of 
            x_t = alpha_t * x + sigma_t * eps"""
        if self.model_type == ModelType.NOISE:
            score_fn = lambda x, t, model, denoising_mask, **kwargs: (
                denoising_mask * model(x, t, **kwargs) /
                (
                    -self.path_sampler.compute_sigma_t(
                        path.expand_t_like_x(t, x)
                    )[0]
                )
            )
        elif self.model_type == ModelType.SCORE:
            score_fn = lambda x, t, model, **kwagrs: model(x, t, **kwagrs)
        elif self.model_type == ModelType.VELOCITY:
            score_fn = lambda x, t, model, denoising_mask, **kwargs: self.path_sampler.get_score_from_velocity(
                denoising_mask * model(x, t, **kwargs),
                x,
                t
            )
        elif self.model_type == ModelType.DATA:
            score_fn = lambda x, t, model, denoising_mask, **kwargs: self.path_sampler.get_score_from_data(
                denoising_mask * model(x, t, **kwargs),
                x,
                t
            )
        else:
            raise NotImplementedError()

        return score_fn


class Sampler:
    """Sampler class for the transport model"""

    def __init__(
        self,
        transport,
    ):
        """Constructor for a general sampler; supporting different sampling methods
        Args:
        - transport: an tranport object specify model prediction & interpolant type
        """

        self.transport = transport
        self.drift = self.transport.get_drift()
        self.score = self.transport.get_score()

    def __get_sde_diffusion_and_drift(self, diffusion_form="SBDM", diffusion_norm=1.0):
        # Mask the diffusion so clean points don't get jittered by noise
        def diffusion_fn(x, t, denoising_mask):
            diffusion = self.transport.path_sampler.compute_diffusion(
                x,
                t,
                form=diffusion_form,
                norm=diffusion_norm
            )
            return denoising_mask * diffusion  # CRITICAL: mask the noise

        def sde_drift(x, t, model, denoising_mask, **kwargs):
            drift_val = denoising_mask * \
                self.drift(x, t, model, denoising_mask, **kwargs)
            score_val = denoising_mask * \
                self.score(x, t, model, denoising_mask, **kwargs)
            # diffusion_fn now needs the mask
            return drift_val + diffusion_fn(x, t, denoising_mask) * score_val

        return sde_drift, diffusion_fn

    def __get_last_step(
        self,
        sde_drift,
        *,
        last_step,
        last_step_size,
    ):
        """Get the last step function of the SDE solver"""

        if last_step is None:
            last_step_fn = \
                lambda x, t, model, **model_kwargs: \
                x
        elif last_step == "Mean":
            last_step_fn = (
                lambda x, t, model, denoising_mask, **model_kwargs: (
                    x + denoising_mask * (
                        sde_drift(x, t, model, denoising_mask, **
                                  model_kwargs) * last_step_size
                    )
                )
            )
        elif last_step == "Tweedie":
            # simple aliasing; the original name was too long
            alpha = self.transport.path_sampler.compute_alpha_t
            sigma = self.transport.path_sampler.compute_sigma_t
            last_step_fn = \
                lambda x, t, model, **model_kwargs: \
                x / alpha(t)[0][0] + (sigma(t)[0][0] ** 2) / \
                alpha(t)[0][0] * self.score(x, t, model, **model_kwargs)
        elif last_step == "Euler":
            last_step_fn = \
                lambda x, t, model, denoising_mask, **model_kwargs: (
                    x + denoising_mask * self.drift(
                        x,
                        t,
                        model,
                        denoising_mask,
                        **model_kwargs
                    ) * last_step_size
                )

        else:
            raise NotImplementedError()

        return last_step_fn

    def sample_sde(
        self,
        *,
        sampling_method="Euler",
        diffusion_form="SBDM",
        diffusion_norm=1.0,
        last_step="Mean",
        last_step_size=0.04,
        num_steps=250,
        time_shift=1.0,
    ):
        if last_step is None:
            last_step_size = 0.0

        sde_drift, sde_diffusion = self.__get_sde_diffusion_and_drift(
            diffusion_form=diffusion_form,
            diffusion_norm=diffusion_norm,
        )

        t0, t1 = self.transport.check_interval(
            self.transport.train_eps,
            self.transport.sample_eps,
            diffusion_form=diffusion_form,
            sde=True,
            eval=True,
            reverse=False,
            last_step_size=last_step_size,
        )

        _sde = sde(
            sde_drift,
            sde_diffusion,
            t0=t0,
            t1=t1,
            num_steps=num_steps,
            sampler_type=sampling_method,
            time_shift=time_shift
        )

        last_step_fn = self.__get_last_step(
            sde_drift,
            last_step=last_step,
            last_step_size=last_step_size
        )

        def _sample(init, model, denoising_mask, **model_kwargs):
            xs = _sde.sample(init, model, denoising_mask, **model_kwargs)
            ts = th.ones(init.size(0), device=init.device) * t1
            x = last_step_fn(
                xs[-1],
                ts,
                model,
                denoising_mask,
                **model_kwargs
            )
            xs.append(x)

            assert len(
                xs) == num_steps, "Samples does not match the number of steps"

            return xs

        return _sample

    def sample_ode(
        self,
        *,
        sampling_method="dopri5",
        num_steps=50,
        atol=1e-6,
        rtol=1e-3,
        reverse=False,
        time_grid="uniform",
        time_shift=1.0,
    ):
        drift = self.drift

        t0, t1 = self.transport.check_interval(
            self.transport.train_eps,
            self.transport.sample_eps,
            sde=False,
            eval=True,
            reverse=reverse,
            last_step_size=0.0,
        )

        _ode = ode(
            drift=drift,
            t0=t0,
            t1=t1,
            sampler_type=sampling_method,
            num_steps=num_steps,
            atol=atol,
            rtol=rtol,
            time_grid=time_grid,
            time_shift=time_shift,
        )

        return _ode.sample

    def sample_ode_likelihood(
        self,
        *,
        sampling_method="dopri5",
        num_steps=50,
        atol=1e-6,
        rtol=1e-3,
    ):
        """returns a sampling function for calculating likelihood with given ODE settings
        Args:
        - sampling_method: type of sampler used in solving the ODE; default to be Dopri5
        - num_steps: 
            - fixed solver (Euler, Heun): the actual number of integration steps performed
            - adaptive solver (Dopri5): the number of datapoints saved during integration; produced by interpolation
        - atol: absolute error tolerance for the solver
        - rtol: relative error tolerance for the solver
        """
        def _likelihood_drift(x, t, model, **model_kwargs):
            x, _ = x
            eps = th.randint(2, x.size(), dtype=th.float,
                             device=x.device) * 2 - 1
            t = th.ones_like(t) * (1 - t)
            with th.enable_grad():
                x.requires_grad = True
                grad = th.autograd.grad(
                    th.sum(self.drift(x, t, model, **model_kwargs) * eps), x)[0]
                logp_grad = th.sum(
                    grad * eps, dim=tuple(range(1, len(x.size()))))
                drift = self.drift(x, t, model, **model_kwargs)
            return (-drift, logp_grad)

        t0, t1 = self.transport.check_interval(
            self.transport.train_eps,
            self.transport.sample_eps,
            sde=False,
            eval=True,
            reverse=False,
            last_step_size=0.0,
        )

        _ode = ode(
            drift=_likelihood_drift,
            t0=t0,
            t1=t1,
            sampler_type=sampling_method,
            num_steps=num_steps,
            atol=atol,
            rtol=rtol,
        )

        def _sample_fn(x, model, **model_kwargs):
            init_logp = th.zeros(x.size(0)).to(x)
            input = (x, init_logp)
            drift, delta_logp = _ode.sample(input, model, **model_kwargs)
            drift, delta_logp = drift[-1], delta_logp[-1]
            prior_logp = self.transport.prior_logp(drift)
            logp = prior_logp - delta_logp
            return logp, drift

        return _sample_fn
