//! Streaming `BufRead`-based ENSDF reader with $O(\text{single dataset})$ memory usage.

use std::io::BufRead;

use crate::error::EnsdfError;
use crate::model::DecayDataset;
use crate::parser::parse_dataset_block;

/// Streaming iterator over ENSDF decay datasets from any [`BufRead`] source.
///
/// Only one dataset block (typically a few kilobytes) is held in memory at a time,
/// making this suitable for ingesting multi-hundred-megabyte full ENSDF archives.
pub struct EnsdfReader<R: BufRead> {
    reader: R,
    line_buf: String,
    block: Vec<String>,
    eof: bool,
}

fn parse_current_block(block: &mut Vec<String>) -> Result<Option<DecayDataset>, EnsdfError> {
    let refs: Vec<&str> = block.iter().map(String::as_str).collect();
    let res = parse_dataset_block(&refs);
    block.clear();
    res
}

fn next_dataset_dyn(
    reader: &mut dyn BufRead,
    line_buf: &mut String,
    block: &mut Vec<String>,
    eof: &mut bool,
) -> Option<Result<DecayDataset, EnsdfError>> {
    loop {
        if *eof {
            return None;
        }
        line_buf.clear();
        match reader.read_line(line_buf) {
            Err(err) => {
                *eof = true;
                return Some(Err(EnsdfError::Io(err.to_string())));
            }
            Ok(0) => {
                *eof = true;
                if block.is_empty() {
                    return None;
                }
                match parse_current_block(block) {
                    Ok(Some(ds)) => return Some(Ok(ds)),
                    Ok(None) => return None,
                    Err(err) => return Some(Err(err)),
                }
            }
            Ok(_) => {
                let trimmed = line_buf.trim_end_matches(['\r', '\n']);
                if trimmed.trim().is_empty() {
                    if !block.is_empty() {
                        match parse_current_block(block) {
                            Ok(Some(ds)) => return Some(Ok(ds)),
                            Ok(None) => {}
                            Err(err) => return Some(Err(err)),
                        }
                    }
                } else {
                    block.push(trimmed.to_string());
                }
            }
        }
    }
}

impl<R: BufRead> EnsdfReader<R> {
    /// Construct a new streaming ENSDF reader wrapping `reader`.
    #[must_use]
    pub const fn new(reader: R) -> Self {
        Self {
            reader,
            line_buf: String::new(),
            block: Vec::new(),
            eof: false,
        }
    }
}

impl<R: BufRead> Iterator for EnsdfReader<R> {
    type Item = Result<DecayDataset, EnsdfError>;

    fn next(&mut self) -> Option<Self::Item> {
        next_dataset_dyn(
            &mut self.reader,
            &mut self.line_buf,
            &mut self.block,
            &mut self.eof,
        )
    }
}

/// Convenience constructor for a streaming [`EnsdfReader`] over any [`BufRead`] source.
#[must_use]
pub const fn parse_ensdf_reader<R: BufRead>(reader: R) -> EnsdfReader<R> {
    EnsdfReader::new(reader)
}

#[cfg(test)]
mod tests {
    use std::io::{self, Cursor, Read};

    use super::*;

    struct FailingReader;

    impl Read for FailingReader {
        fn read(&mut self, _buf: &mut [u8]) -> io::Result<usize> {
            Err(io::Error::other("simulated read failure"))
        }
    }

    const TWO_DATASETS_WITH_ADOPTED: &str = concat!(
        " 90Y     ADOPTED LEVELS                                                         \n",
        " 90Y   L 0.0         2-                                                         \n",
        "\n",
        "\n",
        " 90Y     90SR B- DECAY (28.80 Y)                                                \n",
        " 90SR  P 0.0         0+                28.80 Y   7              545.9     14    \n",
        " 90Y   L 0.0         2-                                                         \n",
        " 90Y   B             100.0                           9.40                 1U    \n",
        "\n",
        " 14N     14C B- DECAY (5700 Y)                                                  \n",
        " 14C   P 0.0         0+                5700 Y    30             156.476   4     \n",
        " 14N   L 0.0         1+                                                         \n",
        " 14N   B             100.0                           9.04                       \n",
    );

    #[test]
    fn streams_multiple_datasets_and_skips_non_decay_blocks() {
        let mut reader = parse_ensdf_reader(Cursor::new(TWO_DATASETS_WITH_ADOPTED));
        let first = reader.next().expect("first").expect("ok");
        assert_eq!(first.parent.nuclide.to_string(), "90Sr");
        let second = reader.next().expect("second").expect("ok");
        assert_eq!(second.parent.nuclide.to_string(), "14C");
        assert!(reader.next().is_none());
        assert!(reader.next().is_none());
    }

    #[test]
    fn streams_eof_with_non_decay_trailing_block() {
        let input = " 90Y     ADOPTED LEVELS\n 90Y   L 0.0         2-\n";
        assert!(parse_ensdf_reader(Cursor::new(input)).next().is_none());
    }

    #[test]
    fn streams_empty_input() {
        assert!(parse_ensdf_reader(Cursor::new("")).next().is_none());
    }

    #[test]
    fn streams_parse_errors_mid_file_and_at_eof() {
        let mid_err = "BADID    BROKEN\n 90SR  P 0.0\n\n";
        let err = parse_ensdf_reader(Cursor::new(mid_err))
            .next()
            .expect("item")
            .expect_err("bad nucid");
        assert_eq!(err, EnsdfError::InvalidNucid("BADID".to_string()));

        let eof_err = "BADID    BROKEN\n 90SR  P 0.0";
        let err = parse_ensdf_reader(Cursor::new(eof_err))
            .next()
            .expect("item")
            .expect_err("bad nucid");
        assert_eq!(err, EnsdfError::InvalidNucid("BADID".to_string()));
    }

    #[test]
    fn streams_io_error() {
        let buf = io::BufReader::new(FailingReader);
        let err = parse_ensdf_reader(buf)
            .next()
            .expect("item")
            .expect_err("io err");
        assert_eq!(err, EnsdfError::Io("simulated read failure".to_string()));
    }
}
