use clap::{Parser, Subcommand};
use rust_tokenizer::{dbg_bytes_json, text_as_bytes, top_pair};

/// Simple command parser
#[derive(Parser, Debug)]
#[command(version, about, long_about = None)]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand, Clone, PartialEq, Eq, Hash)]
enum Command {
    Bytes,
    TopPair,
}

fn main() {
    let args = Args::parse();

    match args.command {
        Command::Bytes => {
            let bytes = text_as_bytes("Hello, world!");
            println!("{}", dbg_bytes_json(&bytes));
        }

        Command::TopPair => {
            let json_arr = "[1, 2, 3, 1, 2]";
            let json_arr: Vec<u16> = serde_json::from_str(json_arr).unwrap();
            let res = top_pair(&json_arr).unwrap();
            println!("{}, {}", res.0, res.1);
        }
    }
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

        let commands: HashSet<Command> = [Command::Bytes, Command::TopPair].into_iter().collect();
        assert_eq!(commands.len(), 2);
    }
}
