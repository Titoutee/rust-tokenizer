use clap::{Parser, Subcommand, ValueEnum};
use rust_tokenizer::{
    IdCount, PretokenizeMode, decode, encode_with_gpt2_vocab, encode_with_pretokenize, merge_pairs,
    parse_pair, text_as_bytes, top_pair, train,
};
use std::io;

/// Simple command parser
#[derive(Parser, Debug)]
#[command(version, about, long_about = None)]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, ValueEnum)]
enum CliPretokenizeMode {
    Gpt2,
}

impl From<CliPretokenizeMode> for PretokenizeMode {
    fn from(mode: CliPretokenizeMode) -> Self {
        match mode {
            CliPretokenizeMode::Gpt2 => PretokenizeMode::Gpt2,
        }
    }
}

#[derive(Debug, Subcommand, Clone, PartialEq, Eq, Hash)]
enum Command {
    Bytes,
    TopPair,
    MergePairs {
        #[arg(long, value_parser = parse_pair)]
        pair: (i32, i32),
    },
    Train {
        #[arg(short)]
        text_file: String,

        #[arg(long)]
        num_merges: usize,
    },
    Encode {
        #[arg(
            value_name = "TEXT_FILE",
            required_unless_present = "text_file_option",
            conflicts_with = "text_file_option"
        )]
        text_file: Option<String>,

        #[arg(short, conflicts_with = "text_file")]
        text_file_option: Option<String>,

        #[arg(
            long,
            alias = "merges",
            required_unless_present = "vocab",
            conflicts_with = "vocab"
        )]
        merges_file: Option<String>, // .json file path

        #[arg(long, value_enum)]
        pretokenize: Option<CliPretokenizeMode>,

        #[arg(long)]
        vocab: Option<String>,
    },
    Decode {
        #[arg(short)]
        json_file: String,

        #[arg(long)]
        merges: String, // .json file path
    },
}

fn main() -> Result<(), io::Error> {
    let args = Args::parse();
    let mut count = IdCount::default();

    match args.command {
        Command::Bytes => {
            let bytes = text_as_bytes("Hello, world!");
            println!("{}", serde_json::to_string(&bytes)?);
        }

        Command::TopPair => {
            let json_arr = "[1, 2, 3, 1, 2]";
            let json_arr: Vec<u16> = serde_json::from_str(json_arr).unwrap();
            let res = top_pair(&json_arr).unwrap();
            println!("{}, {}", res.0, res.1);
        }

        Command::MergePairs { pair } => {
            let pair = (pair.0 as u16, pair.1 as u16);
            let json_arr = "[1, 2, 3, 1, 2]";
            let mut json_arr: Vec<u16> = serde_json::from_str(json_arr).unwrap();
            let res = merge_pairs(&mut json_arr[..], pair, &mut count);
            println!("{}", serde_json::to_string(&res)?);
        }

        Command::Train {
            text_file,
            num_merges,
        } => {
            let bytes: Vec<u16> = std::fs::read_to_string(&text_file)?
                .as_bytes()
                .iter()
                .map(|&c| c as u16)
                .collect();

            let res = train(&bytes, num_merges, &mut count);
            println!("{}", serde_json::to_string(&res)?);
        }

        Command::Encode {
            text_file,
            text_file_option,
            merges_file,
            pretokenize,
            vocab,
        } => {
            let text_file = text_file.or(text_file_option).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "a text file path is required")
            })?;
            let text = std::fs::read_to_string(&text_file)?;

            let res = if let Some(vocab_dir) = vocab {
                let vocab_json =
                    std::fs::read_to_string(std::path::Path::new(&vocab_dir).join("vocab.json"))?;
                let merges_txt =
                    std::fs::read_to_string(std::path::Path::new(&vocab_dir).join("merges.txt"))?;
                encode_with_gpt2_vocab(&text, &vocab_json, &merges_txt)
                    .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?
            } else {
                let merges_file = merges_file.ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "--merges-file is required")
                })?;
                let json_raw = std::fs::read_to_string(merges_file)?;
                let merges: Vec<(u16, u16)> = serde_json::from_str(&json_raw)?;

                let pretokenize_mode = pretokenize.map(Into::into);
                encode_with_pretokenize(&text, &merges, &mut count, pretokenize_mode)
            };
            println!("{}", serde_json::to_string(&res)?);
        }

        Command::Decode { json_file, merges } => {
            let json_raw_ids = std::fs::read_to_string(&json_file)?;
            let json_ids: Vec<u16> = serde_json::from_str(&json_raw_ids)?;
            let json_raw_merges = std::fs::read_to_string(merges)?;
            let json_merges: Vec<(u16, u16)> = serde_json::from_str(&json_raw_merges)?;
            let res = decode(&json_ids, &json_merges);

            println!("{}", res);
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_bytes_command() {
        let args = Args::try_parse_from(["rust-tokenizer", "bytes"]).unwrap();
        assert_eq!(args.command, Command::Bytes);
    }

    #[test]
    fn parses_top_pair_command() {
        let args = Args::try_parse_from(["rust-tokenizer", "top-pair"]).unwrap();
        assert_eq!(args.command, Command::TopPair);
    }

    #[test]
    fn parses_encode_with_vocab_directory() {
        let args =
            Args::try_parse_from(["rust-tokenizer", "encode", "text.txt", "--vocab", "gpt2"])
                .unwrap();
        assert!(matches!(
            args.command,
            Command::Encode {
                text_file: Some(path),
                vocab: Some(vocab),
                ..
            } if path == "text.txt" && vocab == "gpt2"
        ));
    }

    #[test]
    fn parses_encode_with_legacy_text_file_option() {
        let args = Args::try_parse_from([
            "rust-tokenizer",
            "encode",
            "-t",
            "text.txt",
            "--merges",
            "merges.json",
        ])
        .unwrap();
        assert!(matches!(
            args.command,
            Command::Encode {
                text_file_option: Some(path),
                merges_file: Some(merges),
                ..
            } if path == "text.txt" && merges == "merges.json"
        ));
    }

    #[test]
    fn parses_merge_pairs_command() {
        let args =
            Args::try_parse_from(["rust-tokenizer", "merge-pairs", "--pair", "1,2"]).unwrap();
        assert_eq!(args.command, Command::MergePairs { pair: (1, 2) });
    }

    #[test]
    fn rejects_missing_command() {
        assert!(Args::try_parse_from(["rust-tokenizer"]).is_err());
    }

    #[test]
    fn rejects_unknown_command() {
        assert!(Args::try_parse_from(["rust-tokenizer", "unknown"]).is_err());
    }

    #[test]
    fn rejects_extra_arguments() {
        assert!(Args::try_parse_from(["rust-tokenizer", "bytes", "extra"]).is_err());
    }

    #[test]
    fn command_variants_can_be_cloned() {
        let command = Command::TopPair;
        assert_eq!(command.clone(), Command::TopPair);
    }

    #[test]
    fn command_variants_implement_hash() {
        use std::collections::HashSet;

        let commands: HashSet<Command> = [
            Command::Bytes,
            Command::TopPair,
            Command::MergePairs { pair: (1, 2) },
        ]
        .into_iter()
        .collect();
        assert_eq!(commands.len(), 3);
    }
}
