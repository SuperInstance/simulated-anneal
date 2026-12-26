//! Reheating strategies for simulated annealing.

use crate::accept::AcceptanceCriterion;
use crate::schedule::TemperatureSchedule;
use crate::Annealer;
use crate::Error;
use crate::SimpleRng;

/// Annealer with periodic reheating: each cycle restarts the schedule from the
/// best state so far, moved by up to `reheat_factor`.
pub struct ReheatingAnnealer {
    pub cycles: usize,
    pub reheat_factor: f64,
}

impl ReheatingAnnealer {
    /// Needs `cycles > 0` and a finite, positive `reheat_factor`.
    pub fn new(cycles: usize, reheat_factor: f64) -> Result<Self, Error> {
        if cycles == 0 || !(reheat_factor > 0.0 && reheat_factor.is_finite()) {
            return Err(Error::BadParameter);
        }
        Ok(Self {
            cycles,
            reheat_factor,
        })
    }

    /// Run annealing with reheating.
    pub fn run<Sch, Acc>(
        &self,
        initial: f64,
        schedule: Sch,
        accept: Acc,
        rng: &mut SimpleRng,
        energy_fn: impl Fn(&f64) -> f64 + Clone + 'static,
        neighbor_fn: impl FnMut(&f64, &mut SimpleRng) -> f64 + Clone + 'static,
    ) -> Result<(f64, f64), Error>
    where
        Sch: TemperatureSchedule + Clone,
        Acc: AcceptanceCriterion + Clone,
    {
        let mut current_state = initial;
        let mut best_state = initial;
        let mut best_energy = energy_fn(&initial);
        if best_energy.is_nan() {
            return Err(Error::NanEnergy);
        }

        for cycle in 0..self.cycles {
            let sched = schedule.clone();
            let acc = accept.clone();
            let neighbor = neighbor_fn.clone();
            let efn = energy_fn.clone();

            let (state, energy) = Annealer::new(current_state, sched, acc, rng)
                .with_energy(move |x: &f64| efn(x))
                .with_neighbor(neighbor)
                .run()?;

            if energy < best_energy {
                best_energy = energy;
                best_state = state;
            }

            if cycle < self.cycles - 1 {
                let perturbation = rng.gen_range(-self.reheat_factor..self.reheat_factor);
                current_state = best_state + perturbation;
            }
        }

        Ok((best_state, best_energy))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ExponentialSchedule, MetropolisAccept};

    #[test]
    fn reheating_improves() {
        let mut rng = SimpleRng::new(42);
        let schedule = ExponentialSchedule::new(30.0, 0.995, 1000).unwrap();
        let rh = ReheatingAnnealer::new(3, 2.0).unwrap();
        let (_best, energy) = rh
            .run(
                10.0,
                schedule,
                MetropolisAccept,
                &mut rng,
                |x: &f64| x * x,
                |x, rng| *x + rng.gen_range(-0.5..0.5),
            )
            .unwrap();
        assert!(energy < 10.0, "got {}", energy);
    }

    #[test]
    fn reheating_refuses_zero() {
        assert!(ReheatingAnnealer::new(0, 1.0).is_err());
    }

    #[test]
    fn reheating_refuses_negative() {
        assert!(ReheatingAnnealer::new(3, -1.0).is_err());
    }

    #[test]
    fn reheating_finds_optimum() {
        let mut rng = SimpleRng::new(123);
        let schedule = ExponentialSchedule::new(50.0, 0.99, 2000).unwrap();
        let rh = ReheatingAnnealer::new(5, 1.0).unwrap();
        let (_best, energy) = rh
            .run(
                -5.0,
                schedule,
                MetropolisAccept,
                &mut rng,
                |x: &f64| (x - 2.0).powi(2),
                |x, rng| *x + rng.gen_range(-1.0..1.0),
            )
            .unwrap();
        assert!(energy < 5.0, "got {}", energy);
    }
}
