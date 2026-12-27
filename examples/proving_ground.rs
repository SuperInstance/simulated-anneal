use simulated_anneal::{Annealer, LinearSchedule, MetropolisAccept, SimpleRng};
fn main() {
    let schedule = LinearSchedule::new(100.0, 0.01, 5000).unwrap();
    let mut rng = SimpleRng::new(42);
    let (best, energy) = Annealer::new(10.0_f64, schedule, MetropolisAccept, &mut rng)
        .with_energy(|x| x * x)
        .with_neighbor(|x, rng| *x + rng.gen_range(-0.5..0.5))
        .run()
        .unwrap();
    let checksum = ((best * 1e9).round() as i64) + ((energy * 1e9).round() as i64);
    println!(
        "PROVING simulated-anneal best={:.9} energy={:.9} checksum={}",
        best, energy, checksum
    );
}
