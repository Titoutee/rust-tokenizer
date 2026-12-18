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
