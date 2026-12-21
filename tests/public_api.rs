use rust_tokenizer::{text_as_bytes, top_pair};

#[test]
fn text_is_encoded_as_utf8_bytes() {
    assert_eq!(text_as_bytes("Aé"), vec![65, 195, 169]);
}

#[test]
fn empty_text_has_no_bytes() {
    assert_eq!(text_as_bytes(""), Vec::<u16>::new());
}

#[test]
fn emoji_is_encoded_as_four_utf8_bytes() {
    assert_eq!(text_as_bytes("👋"), vec![240, 159, 145, 139]);
}

#[test]
fn mixed_ascii_and_unicode_is_encoded_contiguously() {
    assert_eq!(text_as_bytes("a中"), vec![97, 228, 184, 173]);
}

#[test]
fn null_and_control_characters_are_preserved() {
    assert_eq!(text_as_bytes("\0\n\t"), vec![0, 10, 9]);
}

#[test]
fn json_empty_bytes() {
    assert_eq!(serde_json::to_string::<[u16]>(&[]).unwrap(), "[]");
}

#[test]
fn json_byte_range() {
    assert_eq!(
        serde_json::to_string(&[0, 1, 127, 128, 255]).unwrap(),
        "[0,1,127,128,255]"
    );
}

#[test]
fn json_round_trips_input_bytes() {
    let bytes = text_as_bytes("Rust");
    let json = serde_json::to_string(&bytes).unwrap();
    let decoded: Vec<u16> = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, bytes);
}

#[test]
fn top_pair_empty() {
    assert_eq!(top_pair(&[]), None);
}

#[test]
fn top_pair_single_element() {
    assert_eq!(top_pair(&[7]), None);
}

#[test]
fn top_pair_unique_winner() {
    assert_eq!(top_pair(&[10, 20, 10, 20, 10, 20, 30]), Some((10, 20)));
}

#[test]
fn top_pair_repeated_neighbour() {
    assert_eq!(top_pair(&[9, 9, 9, 9]), Some((9, 9)));
}

#[test]
fn top_pair_first_pair_breaks_ties() {
    assert_eq!(top_pair(&[1, 2, 3, 4, 5, 1, 2, 3, 4, 5]), Some((1, 2)));
}

#[test]
fn top_pair_does_not_count_non_adjacent_values() {
    assert_eq!(top_pair(&[1, 2, 1, 2, 3, 4]), Some((1, 2)));
}

#[test]
fn top_pair_handles_alternating_pairs() {
    assert_eq!(top_pair(&[1, 2, 2, 1, 1, 2, 2, 1]), Some((1, 2)));
}
