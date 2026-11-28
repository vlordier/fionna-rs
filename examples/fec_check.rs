fn main() {
    let c_init = 1u32 * 32768 + 1u32;
    let scrambler = fionna_fec::TB5GScrambler::new(c_init, 1);
    let seq = scrambler.generate_sequence(32);
    println!("{:?}", seq);

    let r = fionna_fec::linear::encoding::LinearEncoder::new(vec![
        vec![1, 0, 1, 1, 0],
        vec![0, 1, 1, 0, 1],
        vec![1, 1, 0, 0, 1],
    ]);
    println!("{:?}", r.encode(&[1, 0, 1]));

    let crc = fionna_fec::CRCEncoder::new(fionna_fec::crc::CRCDegree::Crc24A, 32);
    let b: Vec<u8> = (0..32).map(|i| if i % 3 == 0 {1} else {0}).collect();
    println!("{:?}", crc.encode(&b));
}
