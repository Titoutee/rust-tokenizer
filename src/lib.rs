use std::collections::HashMap;
pub mod gpt2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PretokenizeMode {
    Gpt2,
}

pub struct IdCount(u16);

impl Default for IdCount {
    fn default() -> Self {
        IdCount(256)
    }
}

impl IdCount {
    pub fn next(&self) -> u16 {
        self.0.saturating_add(1)
    }

    pub fn next_mut(&mut self) -> u16 {
        self.0 = self.0.saturating_add(1);
        self.0
    }
}

pub fn parse_pair(s: &str) -> Result<(i32, i32), String> {
    let (a, b) = s
        .split_once(',')
        .ok_or_else(|| "Expected format: <VAL1>,<VAL2> (e.g. 1,2)".to_string())?;

    let a = a
        .parse::<i32>()
        .map_err(|_| format!("'{}' is not a valid integer", a))?;
    let b = b
        .parse::<i32>()
        .map_err(|_| format!("'{}' is not a valid integer", b))?;

    Ok((a, b))
}

pub fn text_as_bytes(text: &str) -> Vec<u16> {
    text.as_bytes().iter().map(|&c| c as u16).collect()
}

pub fn top_pair(ids: &[u16]) -> Option<(u16, u16)> {
    let mut counts = HashMap::with_capacity(ids.len().saturating_sub(1));

    for &[a, b] in ids.array_windows() {
        *counts.entry((a, b)).or_insert(0) += 1;
    }

    let mut winner = None;
    let mut winner_count = 0;

    for &[a, b] in ids.array_windows() {
        let pair = (a, b);
        let count = counts[&pair];

        if count > winner_count {
            winner = Some(pair);
            winner_count = count;
        }
    }

    winner
}

pub fn merge_pairs(ids: &[u16], pair: (u16, u16), count: &mut IdCount) -> Vec<u16> {
    let mut merged = Vec::with_capacity(ids.len());
    let mut index = 0;

    while index < ids.len() {
        if index + 1 < ids.len() && (ids[index], ids[index + 1]) == pair {
            merged.push(count.0);
            index += 2;
        } else {
            merged.push(ids[index]);
            index += 1;
        }
    }
    let _ = count.next_mut();
    merged
}

pub fn train(ids: &[u16], num_merges: usize, count: &mut IdCount) -> Vec<(u16, u16)> {
    let mut trained_ids = ids.to_vec();
    let mut merged_pairs = vec![];

    for _ in 0..num_merges {
        let Some(pair) = top_pair(&trained_ids) else {
            break;
        };
        trained_ids = merge_pairs(&trained_ids, pair, count);
        merged_pairs.push(pair);
    }

    merged_pairs
}

pub fn encode(ids: &[u16], merges: &[(u16, u16)], count: &mut IdCount) -> Vec<u16> {
    let mut encoded: Vec<u16> = ids.iter().map(|&c| c as u16).collect();

    for i in 0..merges.len() {
        encoded = merge_pairs(&encoded, merges[i], count);
    }

    encoded
}

pub fn encode_with_pretokenize(
    text: &str,
    merges: &[(u16, u16)],
    count: &mut IdCount,
    pretokenize: Option<PretokenizeMode>,
) -> Vec<u16> {
    match pretokenize {
        Some(PretokenizeMode::Gpt2) => {
            let mut result = Vec::new();
            let chunks = gpt2::PATTERN.find_iter(text).map(Result::unwrap);
            for chunk in chunks {
                let chunk_bytes: Vec<u16> = chunk
                    .as_str()
                    .as_bytes()
                    .iter()
                    .map(|&c| c as u16)
                    .collect();
                let encoded = encode(&chunk_bytes, merges, count);
                result.extend(encoded);
            }
            result
        }
        None => {
            let bytes: Vec<u16> = text.as_bytes().iter().map(|&c| c as u16).collect();
            encode(&bytes, merges, count)
        }
    }
}

pub fn encode_with_gpt2_vocab(
    text: &str,
    vocab_json: &str,
    merges_txt: &str,
) -> Result<Vec<u16>, String> {
    let vocab: HashMap<String, u16> =
        serde_json::from_str(vocab_json).map_err(|error| error.to_string())?;
    let mut lines = merges_txt.lines();
    let header = lines
        .next()
        .ok_or_else(|| "GPT-2 merges file is empty".to_string())?;
    if !header.starts_with("#version") {
        return Err("GPT-2 merges file is missing its version header".to_string());
    }

    let mut merge_ranks = HashMap::new();
    for (rank, line) in lines.enumerate() {
        let mut pair = line.split_whitespace();
        let left = pair
            .next()
            .ok_or_else(|| format!("Invalid merge on line {}", rank + 2))?;
        let right = pair
            .next()
            .ok_or_else(|| format!("Invalid merge on line {}", rank + 2))?;
        if pair.next().is_some() {
            return Err(format!("Invalid merge on line {}", rank + 2));
        }
        merge_ranks.insert((left.to_string(), right.to_string()), rank);
    }

    let mut encoded = Vec::new();
    for chunk in gpt2::PATTERN.find_iter(text) {
        let chunk = chunk.map_err(|error| error.to_string())?;
        let mut symbols: Vec<String> = chunk
            .as_str()
            .as_bytes()
            .iter()
            .map(|&byte| byte_to_unicode(byte).to_string())
            .collect();

        loop {
            let best_pair = symbols
                .windows(2)
                .enumerate()
                .filter_map(|(index, pair)| {
                    merge_ranks
                        .get(&(pair[0].clone(), pair[1].clone()))
                        .map(|&rank| (rank, index))
                })
                .min_by_key(|&(rank, index)| (rank, index));
            let Some((_, best_index)) = best_pair else {
                break;
            };
            let pair = (symbols[best_index].clone(), symbols[best_index + 1].clone());
            let mut merged = Vec::with_capacity(symbols.len());
            let mut index = 0;
            while index < symbols.len() {
                if index + 1 < symbols.len()
                    && symbols[index] == pair.0
                    && symbols[index + 1] == pair.1
                {
                    merged.push(format!("{}{}", pair.0, pair.1));
                    index += 2;
                } else {
                    merged.push(symbols[index].clone());
                    index += 1;
                }
            }
            symbols = merged;
        }

        for symbol in symbols {
            let id = vocab
                .get(&symbol)
                .ok_or_else(|| format!("Token is missing from GPT-2 vocabulary: {symbol:?}"))?;
            encoded.push(*id);
        }
    }

    Ok(encoded)
}

fn byte_to_unicode(byte: u8) -> char {
    if (33..=126).contains(&byte) || (161..=172).contains(&byte) || (174..=255).contains(&byte) {
        byte as char
    } else {
        let mut offset = 0;
        for value in 0..byte {
            if !((33..=126).contains(&value)
                || (161..=172).contains(&value)
                || (174..=255).contains(&value))
            {
                offset += 1;
            }
        }
        char::from_u32(256 + offset).expect("byte encoder maps to a valid Unicode scalar")
    }
}

pub fn decode(ids: &[u16], merges: &[(u16, u16)]) -> String {
    let mut bytes = vec![];

    fn append_id(id: u16, merges: &[(u16, u16)], stack: &mut Vec<u16>, bytes: &mut Vec<u8>) {
        if id < 256 {
            bytes.push(id as u8);
            return;
        }

        if stack.contains(&id) {
            return;
        }

        let Some(index) = id.checked_sub(256).map(|index| index as usize) else {
            return;
        };
        let Some(&(a, b)) = merges.get(index) else {
            return;
        };

        stack.push(id);
        append_id(a, merges, stack, bytes);
        append_id(b, merges, stack, bytes);
        stack.pop();
    }

    let mut stack = vec![];
    for &id in ids {
        append_id(id, merges, &mut stack, &mut bytes);
    }

    String::from_utf8_lossy(&bytes).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_as_bytes_of_ascii_text() {
        assert_eq!(text_as_bytes("hello"), vec![104, 101, 108, 108, 111]);
    }

    #[test]
    fn text_as_bytes_of_empty_text_is_empty() {
        assert!(text_as_bytes("").is_empty());
    }

    #[test]
    fn text_as_bytes_of_unicode_text() {
        let text = "hi 👋";
        let bytes = text_as_bytes(text);
        assert_eq!(
            serde_json::to_string(&bytes).unwrap(),
            "[104,105,32,240,159,145,139]"
        );
    }

    #[test]
    fn text_as_bytes_does_not_normalize_text() {
        assert_ne!(text_as_bytes("e\u{301}"), text_as_bytes("é"));
        assert_eq!(text_as_bytes("e\u{301}"), vec![101, 204, 129]);
        assert_eq!(text_as_bytes("é"), vec![195, 169]);
    }

    #[test]
    fn dbg_bytes_json_formats_empty_slice() {
        assert_eq!(serde_json::to_string::<[u16]>(&[]).unwrap(), "[]");
    }

    #[test]
    fn dbg_bytes_json_formats_ascii_bytes() {
        assert_eq!(
            serde_json::to_string(&[0, 32, 127, 255]).unwrap(),
            "[0,32,127,255]"
        );
    }

    #[test]
    fn dbg_bytes_json_formats_unicode_utf8_bytes() {
        assert_eq!(
            serde_json::to_string(&text_as_bytes("hi 👋")).unwrap(),
            "[104,105,32,240,159,145,139]"
        );
    }

    #[test]
    fn top_pair_returns_none_for_empty_input() {
        assert_eq!(top_pair(&[]), None);
    }

    #[test]
    fn top_pair_returns_none_for_one_item() {
        assert_eq!(top_pair(&[42]), None);
    }

    #[test]
    fn top_pair_finds_repeated_pair() {
        assert_eq!(top_pair(&[1, 2, 3, 1, 2]), Some((1, 2)));
    }

    #[test]
    fn top_pair_supports_zero_values() {
        assert_eq!(top_pair(&[0, 0, 0]), Some((0, 0)));
    }

    #[test]
    fn top_pair_supports_maximum_u16_values() {
        assert_eq!(
            top_pair(&[u16::MAX, u16::MAX, 7]),
            Some((u16::MAX, u16::MAX))
        );
    }

    #[test]
    fn top_pair_uses_first_pair_for_a_tie() {
        assert_eq!(top_pair(&[1, 2, 3, 4, 1, 2, 3, 4]), Some((1, 2)));
    }

    #[test]
    fn top_pair_counts_overlapping_adjacent_pairs() {
        assert_eq!(top_pair(&[5, 5, 5]), Some((5, 5)));
    }

    #[test]
    fn merge_pairs_merges_adjacent_pairs() {
        let mut ids = vec![1, 2, 3, 1, 2];
        let mut count = IdCount::default();
        let merged = merge_pairs(&mut ids, (1, 2), &mut count);
        assert_eq!(merged, vec![256, 3, 256]);
    }

    #[test]
    fn merge_pairs_merges_overlapping_adjacent_pairs() {
        let mut ids = vec![5, 5, 5];
        let mut count = IdCount::default();
        let merged = merge_pairs(&mut ids, (5, 5), &mut count);
        assert_eq!(merged, vec![256, 5]);
    }

    #[test]
    fn train_1() {
        let ids = vec![5, 5, 5];
        let mut count = IdCount::default();
        let trained = train(&ids, 1, &mut count);
        assert_eq!(trained, vec![(5, 5)]);
    }

    #[test]
    fn decode_expands_nested_merge_ids() {
        let merges = vec![(32, 116), (104, 101), (256, 257)];
        assert_eq!(decode(&[258], &merges), " the");
    }

    #[test]
    fn decode_skips_missing_merge_ids() {
        assert_eq!(decode(&[65, 300, 66], &[]), "AB");
    }

    #[test]
    fn decode_skips_cyclic_merge_ids() {
        let merges = vec![(256, 65), (66, 257)];
        assert_eq!(decode(&[256, 257], &merges), "AB");
    }

    #[test]
    fn gpt2_vocab_encoding_maps_bytes_and_applies_ranked_merges() {
        let vocab = r#"{"Ġ": 220, "H": 39, "i": 72, "ĠH": 300, "ĠHi": 301, "!": 0}"#;
        let merges = "#version: 0.2\nĠ H\nĠH i\n";
        assert_eq!(
            encode_with_gpt2_vocab(" Hi!", vocab, merges).unwrap(),
            vec![301, 0]
        );
    }

    #[test]
    fn gpt2_vocab_encoding_uses_gpt2_pretoken_boundaries() {
        let vocab = r#"{"a": 64, "Ċ": 198}"#;
        let merges = "#version: 0.2\nĊ Ċ\n";
        assert_eq!(
            encode_with_gpt2_vocab("a\n\na", vocab, merges).unwrap(),
            vec![64, 198, 198, 64]
        );
    }

    #[test]
    fn gpt2_vocab_encoding_reports_missing_tokens() {
        let error = encode_with_gpt2_vocab("x", "{}", "#version: 0.2\n").unwrap_err();
        assert!(error.contains("missing from GPT-2 vocabulary"));
    }
}
