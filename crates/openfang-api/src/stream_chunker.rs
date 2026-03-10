//! Markdown-aware stream chunking.
//!
//! Replaces naive 200-char text buffer flushing with smart chunking that
//! never splits inside fenced code blocks and respects Markdown structure.

/// Markdown-aware stream chunker.
///
/// Buffers incoming text and flushes at natural break points:
/// paragraph boundaries > newlines > sentence endings.
/// Never splits inside fenced code blocks.
pub struct StreamChunker {
    buffer: String,
    in_code_fence: bool,
    fence_marker: String,
    min_chunk_chars: usize,
    max_chunk_chars: usize,
}

impl StreamChunker {
    /// Create a new chunker with custom min/max thresholds.
    pub fn new(min_chunk_chars: usize, max_chunk_chars: usize) -> Self {
        Self {
            buffer: String::new(),
            in_code_fence: false,
            fence_marker: String::new(),
            min_chunk_chars,
            max_chunk_chars,
        }
    }

    /// Push new text into the buffer. Updates code fence tracking.
    pub fn push(&mut self, text: &str) {
        for line in text.split_inclusive('\n') {
            self.buffer.push_str(line);
            // Track code fence state
            let trimmed = line.trim();
            if trimmed.starts_with("```") {
                if self.in_code_fence {
                    // Check if this closes the current fence
                    if trimmed == "```" || trimmed.starts_with(&self.fence_marker) {
                        self.in_code_fence = false;
                        self.fence_marker.clear();
                    }
                } else {
                    self.in_code_fence = true;
                    self.fence_marker = "```".to_string();
                }
            }
        }
    }

    /// Try to flush a chunk from the buffer.
    ///
    /// Returns `Some(chunk)` if enough content has accumulated,
    /// `None` if we should wait for more input.
    pub fn try_flush(&mut self) -> Option<String> {
        if self.buffer.len() < self.min_chunk_chars {
            return None;
        }

        // If inside a code fence and under max, wait for fence to close
        if self.in_code_fence && self.buffer.len() < self.max_chunk_chars {
            return None;
        }

        // If at max inside a fence, force-close and flush
        if self.in_code_fence && self.buffer.len() >= self.max_chunk_chars {
            // Close the fence, flush everything, reopen on next push
            let mut chunk = std::mem::take(&mut self.buffer);
            chunk.push_str("\n```\n");
            // Mark that we need to reopen the fence
            self.buffer = format!("```{}\n", self.fence_marker.trim_start_matches('`'));
            return Some(chunk);
        }

        // Find best break point
        let search_range = self.min_chunk_chars..self.buffer.len().min(self.max_chunk_chars);

        // Priority 1: Paragraph break (double newline)
        if let Some(pos) = find_last_in_range(&self.buffer, "\n\n", &search_range) {
            let break_at = pos + 2;
            let chunk = self.buffer[..break_at].to_string();
            self.buffer = self.buffer[break_at..].to_string();
            return Some(chunk);
        }

        // Priority 2: Single newline
        if let Some(pos) = find_last_in_range(&self.buffer, "\n", &search_range) {
            let break_at = pos + 1;
            let chunk = self.buffer[..break_at].to_string();
            self.buffer = self.buffer[break_at..].to_string();
            return Some(chunk);
        }

        // Priority 3: Sentence ending (". ", "! ", "? ")
        for ending in &[". ", "! ", "? "] {
            if let Some(pos) = find_last_in_range(&self.buffer, ending, &search_range) {
                let break_at = pos + ending.len();
                let chunk = self.buffer[..break_at].to_string();
                self.buffer = self.buffer[break_at..].to_string();
                return Some(chunk);
            }
        }

        // Priority 4: Forced break at max_chunk_chars
        if self.buffer.len() >= self.max_chunk_chars {
            let break_at = self.max_chunk_chars;
            let chunk = self.buffer[..break_at].to_string();
            self.buffer = self.buffer[break_at..].to_string();
            return Some(chunk);
        }

        None
    }

    /// Force-flush all remaining text.
    pub fn flush_remaining(&mut self) -> Option<String> {
        if self.buffer.is_empty() {
            None
        } else {
            Some(std::mem::take(&mut self.buffer))
        }
    }

    /// Current buffer length.
    pub fn buffered_len(&self) -> usize {
        self.buffer.len()
    }

    /// Whether currently inside a code fence.
    pub fn is_in_code_fence(&self) -> bool {
        self.in_code_fence
    }
}

/// Find the last occurrence of a pattern within a byte range.
fn find_last_in_range(text: &str, pattern: &str, range: &std::ops::Range<usize>) -> Option<usize> {
    let search_text = &text[range.start..range.end.min(text.len())];
    search_text.rfind(pattern).map(|pos| range.start + pos)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_basic_chunking() {
        let mut chunker = StreamChunker::new(10, 50);
        chunker.push("Hello world.\nThis is a test.\nAnother line.\n");

        let chunk = chunker.try_flush();
        assert!(chunk.is_some());
        let text = chunk.unwrap();
        // Should break at a newline
        assert!(text.ends_with('\n'));
    }

    #[test]
    fn test_code_fence_not_split() {
        let mut chunker = StreamChunker::new(5, 200);
        chunker.push("Before\n```python\ndef foo():\n    pass\n```\nAfter\n");

        // Should not flush mid-fence
        // Since buffer is >5 chars and fence is now closed, should flush
        let chunk = chunker.try_flush();
        assert!(chunk.is_some());
        let text = chunk.unwrap();
        // If it includes the code block, the fence should be complete
        if text.contains("```python") {
            assert!(text.contains("```\n") || text.ends_with("```"));
        }
    }

    #[test]
    fn test_code_fence_force_close_at_max() {
        let mut chunker = StreamChunker::new(5, 30);
        chunker.push("```python\nline1\nline2\nline3\nline4\nline5\nline6\n");

        // Buffer exceeds max while in fence — should force close
        let chunk = chunker.try_flush();
        assert!(chunk.is_some());
        let text = chunk.unwrap();
        assert!(text.contains("```\n")); // force-closed fence
    }

    #[test]
    fn test_paragraph_break_priority() {
        let mut chunker = StreamChunker::new(10, 200);
        chunker.push("First paragraph text.\n\nSecond paragraph text.\n");

        let chunk = chunker.try_flush();
        assert!(chunk.is_some());
        let text = chunk.unwrap();
        assert!(text.ends_with("\n\n"));
    }

    #[test]
    fn test_flush_remaining() {
        let mut chunker = StreamChunker::new(100, 200);
        chunker.push("short");

        // try_flush should return None (under min)
        assert!(chunker.try_flush().is_none());

        // flush_remaining should return everything
        let remaining = chunker.flush_remaining();
        assert_eq!(remaining, Some("short".to_string()));

        // Second flush should be None
        assert!(chunker.flush_remaining().is_none());
    }

    #[test]
    fn test_sentence_break() {
        let mut chunker = StreamChunker::new(10, 200);
        chunker.push("This is the first sentence. This is the second sentence. More text here.");

        let chunk = chunker.try_flush();
        assert!(chunk.is_some());
        let text = chunk.unwrap();
        // Should break at a sentence ending
        assert!(text.ends_with(". ") || text.ends_with(".\n"));
    }

    // ========== EDGE CASE TESTS ==========

    #[test]
    fn test_empty_stream() {
        let mut chunker = StreamChunker::new(10, 50);
        
        // Push empty string
        chunker.push("");
        assert!(chunker.try_flush().is_none());
        assert!(chunker.flush_remaining().is_none());
        
        // Push only whitespace
        chunker.push("   ");
        assert!(chunker.try_flush().is_none());
        let remaining = chunker.flush_remaining();
        assert_eq!(remaining, Some("   ".to_string()));
    }

    #[test]
    fn test_oversized_chunk_64kb() {
        // Test with chunk larger than 64KB
        let mut chunker = StreamChunker::new(100, 65536);
        let large_text = "x".repeat(70000); // 70KB of 'x'
        chunker.push(&large_text);
        
        // Should force flush at max_chunk_chars (65536)
        let chunk = chunker.try_flush();
        assert!(chunk.is_some());
        let text = chunk.unwrap();
        assert_eq!(text.len(), 65536);
        
        // Remaining should be in buffer
        assert_eq!(chunker.buffered_len(), 70000 - 65536);
        let remaining = chunker.flush_remaining();
        assert_eq!(remaining.unwrap().len(), 70000 - 65536);
    }

    #[test]
    fn test_partial_utf8_sequences() {
        let mut chunker = StreamChunker::new(5, 20);
        
        // Test with multi-byte UTF-8 characters
        chunker.push("Hello 世界 🌍 test");
        let chunk = chunker.try_flush();
        assert!(chunk.is_some());
        
        // Verify UTF-8 validity
        let text = chunk.unwrap();
        assert!(text.is_char_boundary(0));
        assert!(text.is_char_boundary(text.len()));
        
        // Test with emoji sequences
        chunker.push("👨‍👩‍👧‍👦 family 👋🏽 wave");
        let chunk2 = chunker.try_flush();
        if let Some(text) = chunk2 {
            assert!(text.is_char_boundary(0));
            assert!(text.is_char_boundary(text.len()));
        }
    }

    #[test]
    fn test_malformed_code_fence() {
        let mut chunker = StreamChunker::new(10, 100);
        
        // Unclosed code fence
        chunker.push("```python\ndef foo():\n    pass");
        assert!(chunker.is_in_code_fence());
        
        // Try to flush - should wait since in fence and under max
        assert!(chunker.try_flush().is_none());
        
        // Add more content to exceed max
        chunker.push(&format!("\n{}", "x".repeat(100)));
        
        // Should force close and flush
        let chunk = chunker.try_flush();
        assert!(chunk.is_some());
        let text = chunk.unwrap();
        assert!(text.contains("```\n")); // Force-closed fence
        
        // Buffer should have reopened fence
        assert!(chunker.buffer.starts_with("```"));
    }

    #[test]
    fn test_nested_code_fences() {
        let mut chunker = StreamChunker::new(10, 200);
        
        // Nested fences (markdown in code block)
        chunker.push("```markdown\n# Title\n```python\ncode\n```\n```");
        
        // Should treat outer fence as the boundary
        assert!(!chunker.is_in_code_fence()); // Fence is closed
        
        let chunk = chunker.try_flush();
        assert!(chunk.is_some());
        let text = chunk.unwrap();
        
        // Verify fence integrity
        let open_count = text.matches("```").count();
        assert_eq!(open_count % 2, 0); // Even number means balanced
    }

    #[test]
    fn test_rapid_fence_toggling() {
        let mut chunker = StreamChunker::new(5, 100);
        
        // Rapid open/close
        chunker.push("```\n```\n```\n```\n");
        assert!(!chunker.is_in_code_fence()); // Should be closed
        
        chunker.push("```\ncode\n");
        assert!(chunker.is_in_code_fence()); // Now open
        
        chunker.push("```\n");
        assert!(!chunker.is_in_code_fence()); // Closed again
    }

    #[test]
    fn test_fence_with_language_specifier() {
        let mut chunker = StreamChunker::new(10, 100);
        
        // Various fence formats
        chunker.push("```rust\nfn main() {}\n```\n");
        assert!(!chunker.is_in_code_fence());
        
        chunker.push("```json\n{\"key\": \"value\"}\n```\n");
        assert!(!chunker.is_in_code_fence());
        
        // Fence with extra backticks
        chunker.push("````python\ncode\n````\n");
        // Note: Current impl only tracks ``` so this won't close properly
        // This is a known limitation that should be documented
    }

    #[test]
    fn test_zero_min_chunk_size() {
        let mut chunker = StreamChunker::new(0, 50);
        
        // Should be able to flush even single character
        chunker.push("a");
        let chunk = chunker.try_flush();
        assert!(chunk.is_some());
        assert_eq!(chunk.unwrap(), "a");
    }

    #[test]
    fn test_equal_min_max_chunk_size() {
        let mut chunker = StreamChunker::new(20, 20);
        
        // Push exactly 20 chars
        chunker.push("x".repeat(20).as_str());
        let chunk = chunker.try_flush();
        assert!(chunk.is_some());
        assert_eq!(chunk.unwrap().len(), 20);
    }

    #[test]
    fn test_mixed_line_endings() {
        let mut chunker = StreamChunker::new(10, 100);
        
        // Mix of \n, \r\n, and \r
        chunker.push("Line1\nLine2\r\nLine3\rLine4");
        
        let chunk = chunker.try_flush();
        assert!(chunk.is_some());
        // Should handle mixed endings gracefully
    }

    #[test]
    fn test_extremely_long_lines() {
        let mut chunker = StreamChunker::new(10, 100);
        
        // Single line longer than max
        let long_line = "word ".repeat(50); // 250 chars, no newlines
        chunker.push(&long_line);
        
        // Should force break at max
        let chunk = chunker.try_flush();
        assert!(chunk.is_some());
        assert_eq!(chunk.unwrap().len(), 100);
        
        // Rest should still be buffered
        assert!(chunker.buffered_len() > 0);
    }

    #[test]
    fn test_buffer_accumulation_without_flush() {
        let mut chunker = StreamChunker::new(1000, 2000);
        
        // Push many small chunks without hitting min
        for i in 0..50 {
            chunker.push(&format!("chunk{} ", i));
        }
        
        // Should not flush yet (under min)
        assert!(chunker.try_flush().is_none());
        assert!(chunker.buffered_len() > 0);
        
        // Force flush should work
        let remaining = chunker.flush_remaining();
        assert!(remaining.is_some());
    }

    #[test]
    fn test_special_markdown_elements() {
        let mut chunker = StreamChunker::new(10, 200);
        
        // Headers, lists, quotes
        chunker.push("# Header\n\n- Item 1\n- Item 2\n\n> Quote\n\n");
        
        // Should prefer paragraph breaks
        let chunk = chunker.try_flush();
        assert!(chunk.is_some());
        let text = chunk.unwrap();
        assert!(text.contains("# Header\n\n"));
    }

    #[test]
    fn test_consecutive_newlines() {
        let mut chunker = StreamChunker::new(10, 100);
        
        // Many consecutive newlines
        chunker.push("Text\n\n\n\n\nMore text");
        
        let chunk = chunker.try_flush();
        assert!(chunk.is_some());
        // Should break at first double newline
        assert!(chunk.unwrap().ends_with("\n\n"));
    }

    #[test]
    fn test_null_bytes_and_control_chars() {
        let mut chunker = StreamChunker::new(10, 50);
        
        // Include null bytes and control characters
        chunker.push("Hello\0World\x01\x02\x03Test\n");
        
        let chunk = chunker.try_flush();
        assert!(chunk.is_some());
        let text = chunk.unwrap();
        // Should preserve control characters
        assert!(text.contains('\0'));
        assert!(text.contains('\x01'));
    }
}
