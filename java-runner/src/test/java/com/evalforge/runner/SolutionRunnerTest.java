package com.evalforge.runner;

import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

class SolutionRunnerTest {

    @Test
    void sumAboveHandlesNullAndThreshold() {
        assertEquals(0, SolutionRunner.sumAbove(null, 10));
        assertEquals(30, SolutionRunner.sumAbove(new int[] {5, 10, 12, 18}, 10));
    }

    @Test
    void deduplicateWithRateLimitEnforcesIdempotencyAndQuota() {
        List<Map<String, String>> events = List.of(
                Map.of("request_id", "r1", "user_id", "u1"),
                Map.of("request_id", "r1", "user_id", "u1"),
                Map.of("request_id", "r2", "user_id", "u1"),
                Map.of("request_id", "r3", "user_id", "u1"),
                Map.of("request_id", "r4", "user_id", "u2")
        );
        List<String> accepted = SolutionRunner.deduplicateWithRateLimit(events, 2);
        assertEquals(List.of("r1", "r2", "r4"), accepted);
    }
}
