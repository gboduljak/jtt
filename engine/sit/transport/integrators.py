
import torch as th
from torchdiffeq import odeint


class sde:
    """SDE solver class"""

    def __init__(
        self,
        drift,
        diffusion,
        *,
        t0,
        t1,
        num_steps,
        sampler_type,
        time_shift=1.0,
    ):
        assert t0 < t1, "SDE sampler has to be in forward time"

        self.num_timesteps = num_steps
        self.t = th.linspace(t0, t1, num_steps)
        self.uniform = time_shift == 1.0
        if time_shift != 1.0:
            assert sampler_type == "Euler", "the shifted grid is implemented for Euler-Maruyama"
            u = th.linspace(0, 1, num_steps)
            self.t = t0 + (t1 - t0) * u / (u + time_shift * (1 - u))
        self.dt = self.t[1] - self.t[0]
        self.drift = drift
        self.diffusion = diffusion
        self.sampler_type = sampler_type

    def __Euler_Maruyama_step(self, x, mean_x, t, model, denoising_mask, dt=None, **model_kwargs):
        dt = self.dt if dt is None else dt
        w_cur = th.randn(x.size()).to(x)
        t = th.ones(x.size(0)).to(x) * t
        dw = w_cur * th.sqrt(dt)
        drift = denoising_mask * (
            self.drift(x, t, model, denoising_mask, **model_kwargs)
        )
        diffusion = denoising_mask * self.diffusion(x, t, denoising_mask)
        mean_x = x + drift * dt
        x = mean_x + th.sqrt(2 * diffusion) * dw
        return x, mean_x

    def __Heun_step(self, x, _, t, model, **model_kwargs):
        w_cur = th.randn(x.size()).to(x)
        dw = w_cur * th.sqrt(self.dt)
        t_cur = th.ones(x.size(0)).to(x) * t
        diffusion = self.diffusion(x, t_cur)
        xhat = x + th.sqrt(2 * diffusion) * dw
        K1 = self.drift(xhat, t_cur, model, **model_kwargs)
        xp = xhat + self.dt * K1
        K2 = self.drift(xp, t_cur + self.dt, model, **model_kwargs)
        # at last time point we do not perform the heun step
        return xhat + 0.5 * self.dt * (K1 + K2), xhat

    def __forward_fn(self):
        """TODO: generalize here by adding all private functions ending with steps to it"""
        sampler_dict = {
            "Euler": self.__Euler_Maruyama_step,
            "Heun": self.__Heun_step,
        }

        try:
            sampler = sampler_dict[self.sampler_type]
        except:
            raise NotImplementedError("Smapler type not implemented.")

        return sampler

    def sample(self, init, model, denoising_mask, **model_kwargs):
        """forward loop of sde"""
        x = init
        mean_x = init
        samples = []
        sampler = self.__forward_fn()
        uniform = self.uniform
        for ti, dt in zip(self.t[:-1], self.t.diff()):
            with th.no_grad():
                x, mean_x = sampler(
                    x,
                    mean_x,
                    ti,
                    model,
                    denoising_mask,
                    **({} if uniform else {"dt": dt}),
                    **model_kwargs
                )
                samples.append(x)

        return samples


class ode:
    """ODE solver class"""

    def __init__(
        self,
        drift,
        *,
        t0,
        t1,
        sampler_type,
        num_steps,
        atol,
        rtol,
        time_grid="uniform",
        time_shift=1.0,
    ):
        assert time_grid in ("uniform", "logit-normal"), time_grid
        self.drift = drift
        self.t = th.linspace(t0, t1, num_steps)
        if time_grid != "uniform" or time_shift != 1.0:
            u = th.linspace(0, 1, num_steps)
            if time_grid == "logit-normal":
                u = th.sigmoid(th.special.ndtri(u))
            u = u / (u + time_shift * (1 - u))
            self.t = t0 + (t1 - t0) * u
        self.atol = atol
        self.rtol = rtol
        self.sampler_type = sampler_type

    def sample(self, x, model, denoising_mask, **model_kwargs):

        device = x[0].device if isinstance(x, tuple) else x.device

        def _fn(t, x):
            # query_points: [b, ]
            t = th.ones(x[0].size(0)).to(device) * t if isinstance(x,
                                                                   tuple) else th.ones(x.size(0)).to(device) * t
            model_output = denoising_mask * (
                self.drift(x, t, model, denoising_mask, **model_kwargs)
            )
            return model_output

        t = self.t.to(device)
        atol = [self.atol] * len(x) if isinstance(x, tuple) else [self.atol]
        rtol = [self.rtol] * len(x) if isinstance(x, tuple) else [self.rtol]
        samples = odeint(
            _fn,
            x,
            t,
            method=self.sampler_type,
            atol=atol,
            rtol=rtol
        )
        return samples
