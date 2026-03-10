//! Streaming duplicate detection.
//!
//! Detects when the LLM repeats text that was already sent (e.g., repeating
//! tool output verbatim). Uses exact + normalized matching with a sliding window.

/// Minimum text length to consider for deduplication.
const MIN_DEDUP_LENGTH: usize = 10;

/// Number of recent chunks to keep in the dedup window.
const DEDUP_WINDOW: usize = 50;

/// Streaming duplicate detector.
pub struct StreamDedup {
    /// Recent chunks (exact text).
    recent_chunks: Vec<String>,
    /// Recent chunks (normalized: lowercased, whitespace-collapsed).
    recent_normalized: Vec<String>,
}

impl StreamDedup {
    /// Create a new dedup detector.
    pub fn new() -> Self {
        Self {
            recent_chunks: Vec::with_capacity(DEDUP_WINDOW),
            recent_normalized: Vec::with_capacity(DEDUP_WINDOW),
        }
    }

    /// Check if text is a duplicate of recently sent content.
    ///
    /// Returns `true` if the text matches (exact or normalized) any
    /// recent chunk. Skips very short texts.
    pub fn is_duplicate(&self, text: &str) -> bool {
        if text.len() < MIN_DEDUP_LENGTH {
            return false;
        }

        // Exact match
        if self.recent_chunks.iter().any(|c| c == text) {
            return true;
        }

        // Normalized match
        let normalized = normalize(text);
        self.recent_normalized.iter().any(|c| c == &normalized)
    }

    /// Record text that was successfully sent to the client.
    pub fn record_sent(&mut self, text: &str) {
        if text.len() < MIN_DEDUP_LENGTH {
            return;
        }

        // Evict oldest if at capacity
        if self.recent_chunks.len() >= DEDUP_WINDOW {
            self.recent_chunks.remove(0);
            self.recent_normalized.remove(0);
        }

        self.recent_chunks.push(text.to_string());
        self.recent_normalized.push(normalize(text));
    }

    /// Clear the dedup window.
    pub fn clear(&mut self) {
        self.recent_chunks.clear();
        self.recent_normalized.clear();
    }
}

impl Default for StreamDedup {
    fn default() -> Self {
        Self::new()
    }
}

/// Normalize text for fuzzy matching: lowercase + collapse whitespace.
fn normalize(text: &str) -> String {
    let mut result = String::with_capacity(text.len());
    let mut last_was_space = false;

    for ch in text.chars() {
        if ch.is_whitespace() {
            if !last_was_space {
                result.push(' ');
                last_was_space = true;
            }
        } else {
            result.push(ch.to_lowercase().next().unwrap_or(ch));
            last_was_space = false;
        }
    }

    result.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exact_match_detected() {
        let mut dedup = StreamDedup::new();
        dedup.record_sent("This is a test chunk of text that was sent.");
        assert!(dedup.is_duplicate("This is a test chunk of text that was sent."));
    }

    #[test]
    fn test_normalized_match_detected() {
        let mut dedup = StreamDedup::new();
        dedup.record_sent("This is a test chunk");
        // Same text but different whitespace/case
        assert!(dedup.is_duplicate("this  is  a  test  chunk"));
    }

    #[test]
    fn test_short_text_skipped() {
        let mut dedup = StreamDedup::new();
        dedup.record_sent("short");
        assert!(!dedup.is_duplicate("short"));
    }

    #[test]
    fn test_window_rollover() {
        let mut dedup = StreamDedup::new();
        // Fill the window
        for i in 0..DEDUP_WINDOW {
            dedup.record_sent(&format!("chunk number {} is here", i));
        }
        // Add one more — should evict the oldest
        dedup.record_sent("new chunk that is quite long");
        // Oldest should no longer be detected
        assert!(!dedup.is_duplicate("chunk number 0 is here"));
        // Newest should be detected
        assert!(dedup.is_duplicate("new chunk that is quite long"));
    }

    #[test]
    fn test_no_false_positives() {
        let mut dedup = StreamDedup::new();
        dedup.record_sent("The quick brown fox jumps over the lazy dog");
        assert!(!dedup.is_duplicate("A completely different sentence here"));
    }

    #[test]
    fn test_clear() {
        let mut dedup = StreamDedup::new();
        dedup.record_sent("This is test content here");
        assert!(dedup.is_duplicate("This is test content here"));
        dedup.clear();
        assert!(!dedup.is_duplicate("This is test content here"));
    }

    #[test]
    fn test_normalize() {
        assert_eq!(normalize("Hello  World"), "hello world");
        assert_eq!(normalize("  spaced  out  "), "spaced out");
        assert_eq!(normalize("UPPER case"), "upper case");
    }

    // ========== EDGE CASE TESTS ==========

    #[test]
    fn test_empty_stream() {
        let mut dedup = StreamDedup::new();
        
        // Empty string
        dedup.record_sent("");
        assert!(!dedup.is_duplicate(""));
        
        // Only whitespace
        dedup.record_sent("   ");
        assert!(!dedup.is_duplicate("   ")); // Too short
        
        // Empty after normalization
        dedup.record_sent("          "); // 10 spaces
        assert!(!dedup.is_duplicate("          ")); // Still under MIN_DEDUP_LENGTH after trim
    }

    #[test]
    fn test_malformed_json_chunks() {
        let mut dedup = StreamDedup::new();
        
        // Partial JSON that might come through streaming
        dedup.record_sent("{\"content\": \"test");
        assert!(dedup.is_duplicate("{\"content\": \"test"));
        
        // Broken JSON with same content
        dedup.record_sent("{\"msg\": \"hello world\"}");
        assert!(!dedup.is_duplicate("{\"msg\":\"hello world\"}")); // Different spacing
        
        // But normalized should match
        dedup.record_sent("{  \"msg\"  :  \"hello\"  }");
        assert!(dedup.is_duplicate("{ \"msg\" : \"hello\" }"));
    }

    #[test]
    fn test_oversized_chunks_64kb() {
        let mut dedup = StreamDedup::new();
        
        // Create a 70KB string
        let huge_text = "x".repeat(70000);
        dedup.record_sent(&huge_text);
        
        // Should still detect as duplicate
        assert!(dedup.is_duplicate(&huge_text));
        
        // Slightly different huge text
        let mut huge_text2 = "x".repeat(69999);
        huge_text2.push('y');
        assert!(!dedup.is_duplicate(&huge_text2));
    }

    #[test]
    fn test_partial_utf8_sequences() {
        let mut dedup = StreamDedup::new();
        
        // Multi-byte UTF-8 characters
        dedup.record_sent("Hello 世界 🌍");
        assert!(dedup.is_duplicate("Hello 世界 🌍"));
        
        // Same text different emoji
        assert!(!dedup.is_duplicate("Hello 世界 🌎"));
        
        // Complex emoji sequences
        dedup.record_sent("👨‍👩‍👧‍👦 family");
        assert!(dedup.is_duplicate("👨‍👩‍👧‍👦 family"));
        
        // Normalized with different case
        assert!(dedup.is_duplicate("👨‍👩‍👧‍👦 FAMILY"));
    }

    #[test]
    fn test_duplicate_detection_failures() {
        let mut dedup = StreamDedup::new();
        
        // Record a chunk
        dedup.record_sent("The quick brown fox");
        
        // Minor variations that should NOT be duplicates
        assert!(!dedup.is_duplicate("The quick brown foxes")); // Plural
        assert!(!dedup.is_duplicate("The quick brown fo")); // Truncated but still >10 chars
        assert!(!dedup.is_duplicate("A quick brown fox")); // Different article
        
        // Variations that SHOULD be duplicates (normalized)
        assert!(dedup.is_duplicate("the quick brown fox")); // Case
        assert!(dedup.is_duplicate("The  quick  brown  fox")); // Extra spaces
        assert!(dedup.is_duplicate("The\tquick\tbrown\tfox")); // Tabs
    }

    #[test]
    fn test_window_boundary_conditions() {
        let mut dedup = StreamDedup::new();
        
        // Fill exactly to window size
        for i in 0..DEDUP_WINDOW {
            dedup.record_sent(&format!("unique chunk number {}", i));
        }
        
        // All should be detectable
        for i in 0..DEDUP_WINDOW {
            assert!(dedup.is_duplicate(&format!("unique chunk number {}", i)));
        }
        
        // Add one more - should evict first
        dedup.record_sent("overflow chunk here");
        assert!(!dedup.is_duplicate("unique chunk number 0"));
        assert!(dedup.is_duplicate("unique chunk number 1"));
        assert!(dedup.is_duplicate("overflow chunk here"));
    }

    #[test]
    fn test_rapid_duplicate_spam() {
        let mut dedup = StreamDedup::new();
        
        // Same message repeated many times (LLM loop scenario)
        let spam = "I cannot process this request";
        for _ in 0..100 {
            assert!(dedup.is_duplicate(spam) || dedup.recent_chunks.is_empty());
            dedup.record_sent(spam);
            assert!(dedup.is_duplicate(spam));
        }
        
        // Should only have one copy in window
        assert_eq!(dedup.recent_chunks.iter().filter(|&s| s == spam).count(), 1);
    }

    #[test]
    fn test_alternating_duplicates() {
        let mut dedup = StreamDedup::new();
        
        let msg_a = "First message here";
        let msg_b = "Second message here";
        
        // Alternate between two messages
        for _ in 0..25 {
            dedup.record_sent(msg_a);
            assert!(dedup.is_duplicate(msg_a));
            dedup.record_sent(msg_b);
            assert!(dedup.is_duplicate(msg_b));
        }
        
        // Both should still be in window
        assert!(dedup.is_duplicate(msg_a));
        assert!(dedup.is_duplicate(msg_b));
    }

    #[test]
    fn test_special_characters_normalization() {
        let mut dedup = StreamDedup::new();
        
        // Various special characters
        dedup.record_sent("Hello\nWorld\r\nTest");
        assert!(dedup.is_duplicate("Hello World Test")); // Newlines become spaces
        
        dedup.record_sent("Tab\there\ttabs");
        assert!(dedup.is_duplicate("Tab here tabs")); // Tabs become spaces
        
        // Unicode spaces
        dedup.record_sent("No\u{00A0}break\u{00A0}space");
        assert!(dedup.is_duplicate("No break space")); // NBSP becomes space
    }

    #[test]
    fn test_null_bytes_and_control_chars() {
        let mut dedup = StreamDedup::new();
        
        // Null bytes
        dedup.record_sent("Hello\0World\0Test");
        assert!(dedup.is_duplicate("Hello\0World\0Test"));
        
        // Control characters
        dedup.record_sent("Text\x01\x02\x03Data");
        assert!(dedup.is_duplicate("Text\x01\x02\x03Data"));
        
        // Mixed
        let mixed = "Normal\0\x01\x02Text";
        dedup.record_sent(mixed);
        assert!(dedup.is_duplicate(mixed));
    }

    #[test]
    fn test_min_length_boundary() {
        let mut dedup = StreamDedup::new();
        
        // Exactly at boundary (MIN_DEDUP_LENGTH = 10)
        let exactly_10 = "a".repeat(10);
        dedup.record_sent(&exactly_10);
        assert!(dedup.is_duplicate(&exactly_10));
        
        // One less than boundary
        let exactly_9 = "a".repeat(9);
        dedup.record_sent(&exactly_9);
        assert!(!dedup.is_duplicate(&exactly_9));
        
        // One more than boundary
        let exactly_11 = "a".repeat(11);
        dedup.record_sent(&exactly_11);
        assert!(dedup.is_duplicate(&exactly_11));
    }

    #[test]
    fn test_clear_during_operation() {
        let mut dedup = StreamDedup::new();
        
        // Add some entries
        for i in 0..10 {
            dedup.record_sent(&format!("chunk number {}", i));
        }
        
        // Verify they're detected
        assert!(dedup.is_duplicate("chunk number 5"));
        
        // Clear in the middle
        dedup.clear();
        
        // Should no longer detect
        assert!(!dedup.is_duplicate("chunk number 5"));
        
        // Add new entries
        dedup.record_sent("new chunk after clear");
        assert!(dedup.is_duplicate("new chunk after clear"));
    }

    #[test]
    fn test_mixed_content_types() {
        let mut dedup = StreamDedup::new();
        
        // Code block
        dedup.record_sent("```python\ndef foo():\n    pass\n```");
        assert!(dedup.is_duplicate("```python\ndef foo():\n    pass\n```"));
        
        // JSON
        dedup.record_sent(r#"{"key": "value", "num": 123}"#);
        assert!(dedup.is_duplicate(r#"{"key": "value", "num": 123}"#));
        
        // Markdown
        dedup.record_sent("# Header\n\n- Item 1\n- Item 2");
        assert!(dedup.is_duplicate("# Header\n\n- Item 1\n- Item 2"));
    }

    #[test]
    fn test_performance_with_max_window() {
        let mut dedup = StreamDedup::new();
        
        // Fill window with maximum-length strings
        let long_text = "x".repeat(1000);
        for i in 0..DEDUP_WINDOW {
            let unique = format!("{}{}", long_text, i);
            dedup.record_sent(&unique);
        }
        
        // Check performance of lookups
        let start = std::time::Instant::now();
        for i in 0..DEDUP_WINDOW {
            let unique = format!("{}{}", long_text, i);
            assert!(dedup.is_duplicate(&unique));
        }
        let elapsed = start.elapsed();
        
        // Should complete quickly even with large strings
        assert!(elapsed.as_millis() < 100, "Dedup lookup too slow: {:?}", elapsed);
    }

    #[test]
    fn test_case_insensitive_matching() {
        let mut dedup = StreamDedup::new();
        
        // Various case combinations
        dedup.record_sent("Hello World Test");
        assert!(dedup.is_duplicate("hello world test"));
        assert!(dedup.is_duplicate("HELLO WORLD TEST"));
        assert!(dedup.is_duplicate("HeLLo WoRLd TeSt"));
        assert!(dedup.is_duplicate("hello WORLD test"));
    }

    #[test]
    fn test_whitespace_variations() {
        let mut dedup = StreamDedup::new();
        
        let original = "The   quick\tbrown\nfox";
        dedup.record_sent(original);
        
        // All these should match after normalization
        assert!(dedup.is_duplicate("The quick brown fox"));
        assert!(dedup.is_duplicate("The    quick    brown    fox"));
        assert!(dedup.is_duplicate("The\tquick\tbrown\tfox"));
        assert!(dedup.is_duplicate("The\nquick\nbrown\nfox"));
        assert!(dedup.is_duplicate("  The  quick  brown  fox  "));
    }
}
