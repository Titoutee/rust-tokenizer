use std::collections::HashMap;

pub fn text_as_bytes(text: &str) -> Vec<u8> {
    text.as_bytes().to_vec()
}

pub fn dbg_bytes_json(bytes: &[u8]) -> String {
    serde_json::to_string(bytes).unwrap_or_else(|_| "JSON serialisation error".into())
}

pub fn top_pair(ids: &[u16]) -> Option<(u16, u16)> {
    let mut counts = HashMap::with_capacity(ids.len().saturating_sub(1));

    for &[a, b] in ids.array_windows() {
        *counts.entry((a, b)).or_insert(0) += 1;
    }

    counts
        .into_iter()
        .max_by_key(|&(_, count)| count)
        .map(|(pair, _)| pair)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_1() {
        let text = "hi 👋";
        let bytes = text_as_bytes(text);
        assert_eq!(dbg_bytes_json(&bytes), "[104,105,32,240,159,145,139]");
    }
}
