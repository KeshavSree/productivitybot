import Foundation

struct CaptureError: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}

struct CalendarEvent: Codable, Equatable {
    let title: String
    let location: String?
    let start: String
    let end: String
    let timezone: String
}

struct CalendarInput {
    let event: CalendarEvent
    let preview: String

    init(_ input: String, now: Date = Date(), zone: TimeZone = .current) throws {
        var cal = Calendar(identifier: .gregorian)
        cal.timeZone = zone
        func format(_ date: Date, _ pattern: String) -> String {
            let formatter = DateFormatter()
            formatter.locale = Locale(identifier: "en_US_POSIX")
            formatter.calendar = cal
            formatter.timeZone = zone
            formatter.dateFormat = pattern
            return formatter.string(from: date)
        }
        func day(_ raw: String) throws -> Date? {
            let value = raw.lowercased()
            let today = cal.startOfDay(for: now)
            if value == "today" { return today }
            if ["tmr", "tmrw", "tomorrow"].contains(value) { return cal.date(byAdding: .day, value: 1, to: today) }
            let names = ["sunday", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday"]
            if let i = names.firstIndex(where: { value == $0 || value == String($0.prefix(3)) }) {
                return cal.date(byAdding: .day, value: (i + 1 - cal.component(.weekday, from: today) + 7) % 7, to: today)
            }
            if value.range(of: #"^(?:\d{4}-\d{1,2}-\d{1,2}|\d{1,2}/\d{1,2}(?:/\d{4})?)$"#, options: .regularExpression) != nil {
                let iso = value.contains("-")
                let parts = value.split(separator: iso ? "-" : "/").compactMap { Int($0) }
                var year = iso ? parts[0] : (parts.count == 3 ? parts[2] : cal.component(.year, from: today))
                let month = parts[iso ? 1 : 0], d = parts[iso ? 2 : 1]
                if !iso && parts.count == 2 && (month,d) < (cal.component(.month, from: today), cal.component(.day, from: today)) { year += 1 }
                guard let result = cal.date(from: DateComponents(year: year, month: month, day: d)),
                      cal.component(.month, from: result) == month, cal.component(.day, from: result) == d else {
                    throw CaptureError("Check the calendar date.")
                }
                return result
            }
            return nil
        }
        let pieces = input.replacingOccurrences(of: #"\s+@"#, with: "\u{1f}", options: .regularExpression)
            .components(separatedBy: "\u{1f}").map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
        var title = pieces[0]
        var date: Date?
        if let split = title.lastIndex(of: " "), let suffix = try day(String(title[title.index(after: split)...])) {
            title = String(title[..<split]).trimmingCharacters(in: .whitespaces)
            date = suffix
        }
        guard !title.isEmpty else { throw CaptureError("Give the event a title.") }
        var location: String?
        var times: [ClockTime]?
        for part in pieces.dropFirst() {
            guard !part.isEmpty else { throw CaptureError("Add a time, date, or location after @.") }
            if let parsed = try day(part) {
                guard date == nil else { throw CaptureError("Use one event date.") }
                date = parsed
            } else if let parsed = try ClockTime.range(part) {
                guard times == nil else { throw CaptureError("Use one start time or time range.") }
                times = parsed
            } else {
                guard location == nil else { throw CaptureError("Use one location. Try @ tomorrow or @ 3pm for the date or time.") }
                location = part
            }
        }
        guard times != nil || date != nil else { throw CaptureError("Add a time or date, like @ 3pm or @ tomorrow.") }
        let start: Date, end: Date, pattern: String, schedule: String
        if let times {
            let base = date ?? cal.startOfDay(for: now)
            func at(_ time: ClockTime, on day: Date) throws -> Date {
                var parts = cal.dateComponents([.year,.month,.day], from: day)
                parts.hour = time.minutes / 60
                parts.minute = time.minutes % 60
                guard let value = cal.date(from: parts), cal.component(.hour, from: value) == parts.hour else {
                    throw CaptureError("That time does not exist on this date.")
                }
                return value
            }
            let candidate = try at(times[0], on: base)
            let startsTomorrow = date == nil && candidate < cal.dateInterval(of: .minute, for: now)!.start
            start = try at(times[0], on: startsTomorrow ? cal.date(byAdding: .day, value: 1, to: base)! : base)
            if times.count == 2 {
                let overnight = times[1].minutes < times[0].minutes
                let endDay = overnight ? cal.date(byAdding: .day, value: 1, to: start)! : start
                end = try at(times[1], on: endDay)
                guard start < end else { throw CaptureError("Choose a different end time.") }
            } else {
                end = start.addingTimeInterval(3600)
            }
            pattern = "yyyy-MM-dd'T'HH:mm:ssXXX"
            schedule = format(start,"EEE, MMM d · h:mm a") + " – " + format(end,cal.isDate(start,inSameDayAs:end) ? "h:mm a" : "EEE h:mm a")
        } else {
            start = date!
            end = cal.date(byAdding: .day, value: 1, to: start)!
            pattern = "yyyy-MM-dd"
            schedule = format(start,"EEE, MMM d") + " · All day"
        }
        event = CalendarEvent(title: title, location: location, start: format(start,pattern),
                              end: format(end,pattern), timezone: zone.identifier)
        preview = [schedule, location].compactMap { $0 }.joined(separator: " · ")
    }
}

private struct ClockTime {
    let minutes: Int

    static func range(_ input: String) throws -> [ClockTime]? {
        let value = input.lowercased().trimmingCharacters(in: .whitespaces)
        let token = #"(?:\d{1,2}(?::\d{2})?\s*(?:am|pm)?|noon|midnight)"#
        let separator = #"\s*(?:\bto\b|[-–—])\s*"#
        guard value.range(of: "^(?:\(token))(?:\(separator)\(token))?$", options: .regularExpression) != nil else {
            if value.range(of: #"^\d{1,2}(?::|\s*(?:am|pm)\b|\s+to\s+)"#, options: .regularExpression) != nil {
                throw CaptureError("Use a time like 3:30pm or 3pm to 4pm.")
            }
            return nil
        }
        let items = value.replacingOccurrences(of: separator, with: "|", options: .regularExpression)
            .components(separatedBy: "|").map { $0.replacingOccurrences(of: " ", with: "") }
        func minutes(_ item: String) throws -> Int {
            if item == "noon" { return 720 }
            if item == "midnight" { return 0 }
            let hasSuffix = item.hasSuffix("am") || item.hasSuffix("pm")
            let numbers = (hasSuffix ? String(item.dropLast(2)) : item).split(separator: ":")
            guard let hour = Int(numbers[0]), (hasSuffix ? 1...12 : 0...23).contains(hour),
                  let minute = Int(numbers.count > 1 ? String(numbers[1]) : "0"), minute < 60 else {
                throw CaptureError("Check the hours and minutes.")
            }
            return (hasSuffix ? hour % 12 + (item.hasSuffix("pm") ? 12 : 0) : hour) * 60 + minute
        }
        var values = try items.map(minutes)
        // In "3 to 4pm" and "11 to 1pm", choose the nearest preceding 12-hour reading.
        if items.count == 2, items[1].hasSuffix("m"), !items[0].hasSuffix("m"),
           let hour = Int(items[0].split(separator: ":")[0]), (1...12).contains(hour) {
            let am = values[0] % 720
            values[0] = [am, am+720].min { (values[1]-$0+1440)%1440 < (values[1]-$1+1440)%1440 }!
        }
        if items.count == 2, items[0].hasSuffix("m"), !items[1].hasSuffix("m"),
           let hour = Int(items[1].split(separator: ":")[0]), (1...12).contains(hour) {
            let am = values[1] % 720
            values[1] = [am, am+720].min { ($0-values[0]+1440)%1440 < ($1-values[0]+1440)%1440 }!
        }
        return values.map { ClockTime(minutes: $0) }
    }
}
