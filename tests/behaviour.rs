use simulated_anneal::*;
use std::cell::RefCell;
use std::rc::Rc;

fn step(x: &f64, rng: &mut SimpleRng) -> f64 {
    x + rng.gen_range(-1.0..1.0)
}

#[test]
fn run_returns_the_best_state_it_evaluated() {
    for seed in 0..200 {
        let mut rng = SimpleRng::new(seed);
        let seen = Rc::new(RefCell::new(Vec::new()));
        let log = seen.clone();
        let schedule = LinearSchedule::new(100.0, 50.0, 200).unwrap();
        let (state, energy) = Annealer::new(1.0, schedule, MetropolisAccept, &mut rng)
            .with_energy(move |x: &f64| {
                let e = (x * 3.0).sin() + x * x / 50.0;
                log.borrow_mut().push((e, *x));
                e
            })
            .with_neighbor(step)
            .run()
            .unwrap();
        // Plain method: the minimum of everything evaluated.
        let best = seen
            .borrow()
            .iter()
            .copied()
            .fold((f64::INFINITY, 0.0), |a, b| if b.0 < a.0 { b } else { a });
        assert_eq!((energy, state), best, "seed {seed}");
    }
}

#[test]
fn adaptive_schedule_cools_during_a_run() {
    #[derive(Clone)]
    struct Watch(AdaptiveSchedule, Rc<RefCell<Vec<f64>>>);
    impl TemperatureSchedule for Watch {
        fn temperature(&self, step: usize) -> f64 {
            let t = self.0.temperature(step);
            self.1.borrow_mut().push(t);
            t
        }
        fn steps(&self) -> usize {
            self.0.steps()
        }
        fn update(&mut self, rate: f64) {
            self.0.update(rate)
        }
    }
    let temps = Rc::new(RefCell::new(Vec::new()));
    let watch = Watch(
        AdaptiveSchedule::new(100.0, 0.5, 1000, 0.3).unwrap(),
        temps.clone(),
    );
    Annealer::new(0.0, watch, MetropolisAccept, &mut SimpleRng::new(1))
        .with_energy(|x: &f64| x * x)
        .with_neighbor(step)
        .run()
        .unwrap();
    assert!(temps.borrow()[999] < 10.0, "{}", temps.borrow()[999]);
}

#[test]
fn successive_annealers_use_different_random_numbers() {
    let mut rng = SimpleRng::new(5);
    let mut last_candidate = || {
        let seen = Rc::new(RefCell::new(0.0));
        let log = seen.clone();
        Annealer::new(
            0.0,
            LinearSchedule::new(1.0, 1.0, 20).unwrap(),
            MetropolisAccept,
            &mut rng,
        )
        .with_energy(move |x: &f64| {
            *log.borrow_mut() = *x;
            0.0
        })
        .with_neighbor(step)
        .run()
        .unwrap();
        let last = *seen.borrow();
        last
    };
    assert_ne!(last_candidate(), last_candidate());
}

#[test]
fn splitmix64_published_values() {
    // First outputs for seed 0 of Vigna's splitmix64.c.
    let mut rng = SimpleRng::new(0);
    assert_eq!(rng.next_u64(), 0xe220a8397b1dcdaf);
    assert_eq!(rng.next_u64(), 0x6e789e6aa1b965f4);
    assert_eq!(rng.next_u64(), 0x06c45d188009454f);
}

#[test]
fn coin_flips_do_not_alternate() {
    let mut rng = SimpleRng::new(9);
    let flips: Vec<bool> = (0..1000).map(|_| rng.gen_bool()).collect();
    let changes = flips.windows(2).filter(|w| w[0] != w[1]).count();
    assert!((400..600).contains(&changes), "{changes}");
}

#[test]
fn bad_input_is_an_error() {
    assert!(LinearSchedule::new(f64::NAN, 0.0, 5).is_err());
    assert!(LinearSchedule::new(1.0, -1.0, 5).is_err());
    assert!(AdaptiveSchedule::new(1.0, 0.0, 5, 0.5).is_err());
    assert!(AdaptiveSchedule::new(1.0, 0.5, 5, f64::NAN).is_err());
    assert!(ReheatingAnnealer::new(1, f64::INFINITY).is_err());
    let one = LinearSchedule::new(7.0, 1.0, 1).unwrap();
    assert_eq!(one.temperature(0), 7.0);
    let run = |e: fn(&f64) -> f64| {
        Annealer::new(0.0, one.clone(), MetropolisAccept, &mut SimpleRng::new(1))
            .with_energy(e)
            .with_neighbor(step)
            .run()
    };
    assert_eq!(run(|_| f64::NAN), Err(Error::NanEnergy));
    assert_eq!(
        run(|x| if *x == 0.0 { 0.0 } else { f64::NAN }),
        Err(Error::NanEnergy)
    );
    let none = Annealer::new(0.0, one.clone(), MetropolisAccept, &mut SimpleRng::new(1)).run();
    assert_eq!(none, Err(Error::MissingFunction));
    let multi = MultiStartAnnealer::new(2).unwrap();
    let got = multi.run(
        vec![0.0],
        |_| one.clone(),
        MetropolisAccept,
        &mut SimpleRng::new(1),
        |x| *x,
        step,
    );
    assert_eq!(got, Err(Error::BadParameter));
}

#[test]
fn all_infinite_energies_are_reported_as_infinite() {
    let got = MultiStartAnnealer::new(2)
        .unwrap()
        .run(
            vec![1.0, 2.0],
            |_| LinearSchedule::new(1.0, 0.0, 3).unwrap(),
            MetropolisAccept,
            &mut SimpleRng::new(1),
            |_| f64::INFINITY,
            step,
        )
        .unwrap();
    assert_eq!(got.1, f64::INFINITY);
}
