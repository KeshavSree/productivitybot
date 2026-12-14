// Run with swiftc macos/TaraCapture/CalendarInput.swift tests/test_calendar_input.swift -o /tmp/tara-calendar-test
import Foundation

@main
struct CalendarInputTests {
    static func main() throws {
        let zone = TimeZone(identifier: "America/Indiana/Indianapolis")!
        let now = ISO8601DateFormatter().date(from:"2026-12-01T15:00:00Z")!
        func parse(_ input: String) throws -> CalendarEvent {
            try CalendarInput(input, now: now, zone: zone).event
        }
        let lunch = try parse("Lunch @ noon @ Union")
        assert(lunch.title == "Lunch" && lunch.start == "2026-12-01T12:00:00-05:00" && lunch.location == "Union")
        let demo = try parse("Project demo tmr @ 3pm")
        assert(demo.title == "Project demo" && demo.start == "2026-12-02T15:00:00-05:00" && demo.end == "2026-12-02T16:00:00-05:00")
        let fair = try parse("Career fair @ PMU @ Friday")
        assert(fair.location == "PMU" && fair.start == "2026-12-04" && fair.end == "2026-12-05")
        let lab = try parse("Lab @ 11 to 1pm @ Room 207")
        assert(lab.start == "2026-12-01T11:00:00-05:00" && lab.end == "2026-12-01T13:00:00-05:00")
        let night = try parse("Watch party @ 11pm to 1 @ home")
        assert(night.end == "2026-12-02T01:00:00-05:00")
        let email = try parse("Review a@b.com @ 8am")
        assert(email.title == "Review a@b.com" && email.start == "2026-12-02T08:00:00-05:00")
        for bad in ["Title only", "Meeting @ home", "Title @ 25pm", "Title @ 3pm to 3pm", "Title @ 2026-02-30", "Title @ 2027-03-14 @ 2:30am"] {
            assert((try? parse(bad)) == nil, bad)
        }
        print("Calendar parser examples and edge cases passed")
    }
}
