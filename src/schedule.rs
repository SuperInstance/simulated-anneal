//! Temperature schedule strategies for simulated annealing.

use crate::Error;

fn check_temperature(t: f64) -> Result<(), Error> {
    if t.is_finite() && t >= 0.0 {
        Ok(())
    } else {
        Err(Error::BadParameter)
    }
}

/// Trait for temperature schedule strategies.
pub trait TemperatureSchedule: Clone {
    fn temperature(&self, step: usize) -> f64;
    fn steps(&self) -> usize;
    /// Called by `Annealer::run` with the share of moves accepted since the
    /// last call. The default does nothing.
    fn update(&mut self, _acceptance_rate: f64) {}
}

/// Linear cooling schedule.
#[derive(Clone)]
pub struct LinearSchedule {
    t_start: f64,
    t_end: f64,
    steps: usize,
}

impl LinearSchedule {
    /// Temperatures must be finite and not negative, and `steps` positive.
    pub fn new(t_start: f64, t_end: f64, steps: usize) -> Result<Self, Error> {
        check_temperature(t_start)?;
        check_temperature(t_end)?;
        if steps == 0 {
            return Err(Error::BadParameter);
        }
        Ok(Self {
            t_start,
            t_end,
            steps,
        })
    }
}

impl TemperatureSchedule for LinearSchedule {
    fn temperature(&self, step: usize) -> f64 {
        if step >= self.steps {
            return self.t_end;
        }
        let frac = step as f64 / (self.steps - 1).max(1) as f64;
        self.t_start + (self.t_end - self.t_start) * frac
    }

    fn steps(&self) -> usize {
        self.steps
    }
}

/// Exponential cooling schedule: `T(i) = t_start * alpha^i`.
#[derive(Clone)]
pub struct ExponentialSchedule {
    t_start: f64,
    alpha: f64,
    steps: usize,
}

impl ExponentialSchedule {
    /// Needs a finite `t_start >= 0`, `alpha` in (0, 1) and `steps > 0`.
    pub fn new(t_start: f64, alpha: f64, steps: usize) -> Result<Self, Error> {
        check_temperature(t_start)?;
        if !(alpha > 0.0 && alpha < 1.0) || steps == 0 {
            return Err(Error::BadParameter);
        }
        Ok(Self {
            t_start,
            alpha,
            steps,
        })
    }
}

impl TemperatureSchedule for ExponentialSchedule {
    fn temperature(&self, step: usize) -> f64 {
        self.t_start * self.alpha.powf(step as f64)
    }

    fn steps(&self) -> usize {
        self.steps
    }
}

/// Adaptive cooling: the temperature is multiplied by `alpha` when more than
/// `target_rate` of recent moves were accepted, and divided by it (never above
/// `t_start`) otherwise.
#[derive(Clone)]
pub struct AdaptiveSchedule {
    t_start: f64,
    alpha: f64,
    steps: usize,
    target_rate: f64,
    current_temp: f64,
}

impl AdaptiveSchedule {
    /// Needs a finite `t_start >= 0`, `alpha` in (0, 1), `steps > 0` and
    /// `target_rate` in [0, 1].
    pub fn new(t_start: f64, alpha: f64, steps: usize, target_rate: f64) -> Result<Self, Error> {
        check_temperature(t_start)?;
        if !(alpha > 0.0 && alpha < 1.0) || steps == 0 || !(0.0..=1.0).contains(&target_rate) {
            return Err(Error::BadParameter);
        }
        Ok(Self {
            t_start,
            alpha,
            steps,
            target_rate,
            current_temp: t_start,
        })
    }
}

impl TemperatureSchedule for AdaptiveSchedule {
    fn temperature(&self, _step: usize) -> f64 {
        self.current_temp
    }

    fn steps(&self) -> usize {
        self.steps
    }

    fn update(&mut self, acceptance_rate: f64) {
        if acceptance_rate > self.target_rate {
            self.current_temp *= self.alpha;
        } else {
            self.current_temp = (self.current_temp / self.alpha).min(self.t_start);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_decreases() {
        let s = LinearSchedule::new(100.0, 0.0, 100).unwrap();
        for i in 1..100 {
            assert!(s.temperature(i) <= s.temperature(i - 1) + 1e-10);
        }
    }

    #[test]
    fn exponential_positive() {
        let s = ExponentialSchedule::new(100.0, 0.99, 10000).unwrap();
        for i in 0..10000 {
            assert!(s.temperature(i) > 0.0);
        }
    }

    #[test]
    fn adaptive_decreases_on_high_rate() {
        let mut s = AdaptiveSchedule::new(100.0, 0.95, 100, 0.5).unwrap();
        let before = s.current_temp;
        s.update(0.8);
        assert!(s.current_temp < before);
    }

    #[test]
    fn adaptive_increases_on_low_rate() {
        let mut s = AdaptiveSchedule::new(100.0, 0.95, 100, 0.5).unwrap();
        s.current_temp = 10.0;
        let before = s.current_temp;
        s.update(0.1);
        assert!(s.current_temp > before);
    }

    #[test]
    fn linear_refuses_zero_steps() {
        assert!(LinearSchedule::new(100.0, 0.0, 0).is_err());
    }

    #[test]
    fn exponential_refuses_bad_alpha() {
        assert!(ExponentialSchedule::new(100.0, 1.5, 100).is_err());
    }
}
