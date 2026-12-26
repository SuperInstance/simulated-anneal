//! Multi-start simulated annealing variant.

use crate::accept::AcceptanceCriterion;
use crate::schedule::TemperatureSchedule;
use crate::Annealer;
use crate::Error;
use crate::SimpleRng;

/// Multi-start annealer.
pub struct MultiStartAnnealer {
    pub num_starts: usize,
}

impl MultiStartAnnealer {
    /// Needs at least one start.
    pub fn new(num_starts: usize) -> Result<Self, Error> {
        if num_starts == 0 {
            return Err(Error::BadParameter);
        }
        Ok(Self { num_starts })
    }

    /// Run multi-start annealing.
    pub fn run<Sch, Acc>(
        &self,
        initial_states: Vec<f64>,
        schedule_factory: impl Fn(usize) -> Sch,
        accept: Acc,
        rng: &mut SimpleRng,
        energy_fn: impl Fn(&f64) -> f64 + Clone + 'static,
        neighbor_fn: impl FnMut(&f64, &mut SimpleRng) -> f64 + Clone + 'static,
    ) -> Result<(f64, f64), Error>
    where
        Sch: TemperatureSchedule,
        Acc: AcceptanceCriterion + Clone,
    {
        if initial_states.len() != self.num_starts {
            return Err(Error::BadParameter);
        }

        let mut best: Option<(f64, f64)> = None;

        for (i, init) in initial_states.into_iter().enumerate() {
            let schedule = schedule_factory(i);
            let acc = accept.clone();
            let neighbor = neighbor_fn.clone();
            let efn = energy_fn.clone();
            let (state, energy) = Annealer::new(init, schedule, acc, rng)
                .with_energy(move |x: &f64| efn(x))
                .with_neighbor(neighbor)
                .run()?;

            if best.is_none_or(|(_, b)| energy < b) {
                best = Some((state, energy));
            }
        }

        best.ok_or(Error::BadParameter)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LinearSchedule, MetropolisAccept};

    #[test]
    fn multistart_finds_solution() {
        let mut rng = SimpleRng::new(42);
        let ms = MultiStartAnnealer::new(3).unwrap();
        let (_best, energy) = ms
            .run(
                vec![-10.0, 10.0, 0.0],
                |_| LinearSchedule::new(50.0, 0.01, 2000).unwrap(),
                MetropolisAccept,
                &mut rng,
                |x: &f64| x * x,
                |x, rng| *x + rng.gen_range(-1.0..1.0),
            )
            .unwrap();
        assert!(energy < 10.0, "got {}", energy);
    }

    #[test]
    fn multistart_refuses_zero() {
        assert!(MultiStartAnnealer::new(0).is_err());
    }

    #[test]
    fn multistart_single() {
        let mut rng = SimpleRng::new(42);
        let ms = MultiStartAnnealer::new(1).unwrap();
        let (_best, energy) = ms
            .run(
                vec![5.0],
                |_| LinearSchedule::new(20.0, 0.01, 500).unwrap(),
                MetropolisAccept,
                &mut rng,
                |x: &f64| (x - 3.0).powi(2),
                |x, rng| *x + rng.gen_range(-0.5..0.5),
            )
            .unwrap();
        assert!(energy < 10.0);
    }
}
