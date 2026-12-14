import AppKit
import Carbon.HIToolbox
import CryptoKit
import Security

let worker = URL(string: "https://16.58.136.14/text")!
let keyQuery: [String: Any] = [
    kSecClass as String: kSecClassGenericPassword,
    kSecAttrService as String: "com.tara.capture",
    kSecAttrAccount as String: "text-intake"
]

func deviceKey(create: Bool = false) throws -> Data {
    var lookup = keyQuery
    lookup[kSecReturnData as String] = true
    var found: CFTypeRef?
    let status = SecItemCopyMatching(lookup as CFDictionary, &found)
    if status == errSecSuccess, let data = found as? Data { return data }
    guard create && status == errSecItemNotFound else { throw CaptureError("Unlock your login Keychain or pair Tara Capture.") }
    var bytes = [UInt8](repeating: 0, count: 32)
    guard SecRandomCopyBytes(kSecRandomDefault, bytes.count, &bytes) == errSecSuccess else {
        throw CaptureError("Couldn’t create the Mac capture key.")
    }
    let token = Data(Data(bytes).base64EncodedString().utf8)
    var insert = keyQuery
    insert[kSecValueData as String] = token
    insert[kSecAttrAccessible as String] = kSecAttrAccessibleWhenUnlockedThisDeviceOnly
    guard SecItemAdd(insert as CFDictionary, nil) == errSecSuccess else {
        throw CaptureError("Couldn’t save the Mac capture key.")
    }
    return token
}

struct Entry: Codable {
    let request_id: String
    let text: String?
    var kind: String? = nil
    var event: CalendarEvent? = nil
}

struct Receipt: Decodable {
    let request_id: String
    let action: String
    let sync_status: String
}

class NoRedirect: NSObject, URLSessionTaskDelegate {
    func urlSession(_ session: URLSession, task: URLSessionTask,
                    willPerformHTTPRedirection response: HTTPURLResponse,
                    newRequest request: URLRequest, completionHandler: @escaping (URLRequest?) -> Void) {
        completionHandler(nil)
    }
}

/// Draw the ring, then the two strokes of the confirmation tick at constant pen speed.
final class ConfirmationMark: NSView {
    var progress: CGFloat = 0 { didSet { needsDisplay = true } }

    override func draw(_ dirtyRect: NSRect) {
        NSColor.systemBlue.setStroke()
        let center = NSPoint(x: bounds.midX, y: bounds.midY)
        let ring = NSBezierPath()
        ring.lineWidth = 2.3
        ring.lineCapStyle = .round
        ring.appendArc(withCenter: center, radius: 18, startAngle: 90,
                       endAngle: 90 - 360 * min(1, progress / 0.52), clockwise: true)
        ring.stroke()
        let tick = min(1, max(0, (progress - 0.44) / 0.56))
        guard tick > 0 else { return }
        let path = NSBezierPath()
        path.lineWidth = 2.7
        path.lineJoinStyle = .round
        path.lineCapStyle = .round
        path.move(to: NSPoint(x: center.x - 8, y: center.y))
        let down = min(1, tick / 0.34)
        path.line(to: NSPoint(x: center.x - 8 + 5 * down, y: center.y - 5 * down))
        if tick > 0.34 {
            let up = (tick - 0.34) / 0.66
            path.line(to: NSPoint(x: center.x - 3 + 11 * up, y: center.y - 5 + 12 * up))
        }
        path.stroke()
    }
}

final class DraftView: NSTextView {
    var placeholder = "" { didSet { needsDisplay = true } }

    override func draw(_ dirtyRect: NSRect) {
        super.draw(dirtyRect)
        if string.isEmpty, let font {
            (placeholder as NSString).draw(at: textContainerOrigin, withAttributes: [
                .font: font, .foregroundColor: NSColor.placeholderTextColor
            ])
        }
    }
}

final class CapturePanel: NSPanel {
    var isLaunchingOrb = false

    // This accessory panel has no Edit menu to dispatch the standard shortcuts.
    override func performKeyEquivalent(with event: NSEvent) -> Bool {
        let modifiers = event.modifierFlags.intersection([.command, .shift, .control, .option, .function])
        guard event.type == .keyDown, modifiers == .command,
              let editor = firstResponder as? DraftView else {
            return super.performKeyEquivalent(with: event)
        }
        switch event.charactersIgnoringModifiers?.lowercased() {
        case "c": editor.copy(nil)
        case "x": editor.cut(nil)
        case "v": editor.paste(nil)
        case "a": editor.selectAll(nil)
        default: return super.performKeyEquivalent(with: event)
        }
        return true
    }

    override func constrainFrameRect(_ frameRect: NSRect, to screen: NSScreen?) -> NSRect {
        isLaunchingOrb ? frameRect : super.constrainFrameRect(frameRect, to: screen)
    }
    override var canBecomeKey: Bool { true }
}

final class App: NSObject, NSApplicationDelegate, NSTextViewDelegate {
    let panel = CapturePanel(contentRect: NSRect(x: 0, y: 0, width: 550, height: 68),
                             styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
    let editor = NSView()
    let mark = ConfirmationMark()
    var outsideClick: Any?
    let capturedTitle = NSTextField(labelWithString: "")
    var animation: Timer?
    var restingFrame: NSRect?
    let icon = NSImageView()
    var calendarMode = false
    let field = DraftView()
    let scroll = NSScrollView()
    let compactSize = NSSize(width: 550, height: 68)
    var compactFrame = NSRect.zero
    var resizeTimer: Timer?
    var resizeTarget: NSRect?
    let hint = NSTextField(labelWithString: "")
    var keyRef: EventHotKeyRef?
    let session = URLSession(configuration: .ephemeral, delegate: NoRedirect(), delegateQueue: nil)
    let directory = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        .appendingPathComponent("Tara Capture/Outbox", isDirectory: true)
    var sending = false
    var retry: Timer?
    var retryDelay: TimeInterval = 5
    var state = ""

    func applicationDidFinishLaunching(_ note: Notification) {
        configurePanel()
        var event = EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyPressed))
        let handlerStatus = InstallEventHandler(GetApplicationEventTarget(), { _, _, pointer in
            guard let pointer else { return OSStatus(eventNotHandledErr) }
            Unmanaged<App>.fromOpaque(pointer).takeUnretainedValue().toggle()
            return noErr
        }, 1, &event, Unmanaged.passUnretained(self).toOpaque(), nil)
        let status = RegisterEventHotKey(UInt32(kVK_Space), UInt32(controlKey | shiftKey),
                                         EventHotKeyID(signature: 0x54415241, id: 1),
                                         GetApplicationEventTarget(), OptionBits(kEventHotKeyExclusive), &keyRef)
        if handlerStatus != noErr || status != noErr {
            state = "Control–Shift–Space is unavailable. Release the shortcut and reopen Tara."
            show()
        }
        flush()
    }

    func configurePanel() {
        let content: NSView
        let bounds = NSRect(origin: .zero, size: panel.frame.size)
        if #available(macOS 26.0, *) {
            let glass = NSGlassEffectView(frame: bounds)
            glass.style = .regular
            glass.cornerRadius = bounds.height / 2
            if #available(macOS 27.0, *) {
                glass.effectIsInteractive = true
            }
            content = NSView(frame: bounds)
            glass.contentView = content
            // Match the window's visible silhouette to the glass. Clipping
            // only the glass's own content leaves its outer effects unbounded.
            let shell = NSView(frame: bounds)
            shell.wantsLayer = true
            shell.layer?.cornerRadius = glass.cornerRadius
            shell.layer?.masksToBounds = true
            glass.autoresizingMask = [.width, .height]
            shell.addSubview(glass)
            panel.contentView = shell
        } else {
            let blur = NSVisualEffectView(frame: bounds)
            blur.material = .hudWindow
            blur.state = .active
            blur.wantsLayer = true
            blur.layer?.cornerRadius = bounds.height / 2
            blur.layer?.masksToBounds = true
            panel.contentView = blur
            content = blur
        }
        editor.autoresizingMask = [.width, .height]
        editor.frame = bounds
        content.addSubview(editor)
        mark.translatesAutoresizingMaskIntoConstraints = false
        mark.isHidden = true
        mark.setAccessibilityElement(true)
        mark.setAccessibilityLabel("Task saved on this Mac")
        content.addSubview(mark)
        capturedTitle.font = .systemFont(ofSize: 22)
        capturedTitle.lineBreakMode = .byTruncatingTail
        capturedTitle.maximumNumberOfLines = 1
        capturedTitle.isHidden = true
        content.addSubview(capturedTitle)
        NSLayoutConstraint.activate([
            mark.widthAnchor.constraint(equalToConstant: 44),
            mark.heightAnchor.constraint(equalToConstant: 44),
            mark.trailingAnchor.constraint(equalTo: content.trailingAnchor, constant: -12),
            mark.centerYAnchor.constraint(equalTo: content.centerYAnchor)
        ])
        panel.title = "Tara Capture"
        panel.setAccessibilityLabel("Tara Capture")
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.level = .floating
        panel.hidesOnDeactivate = false
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .transient]
        updateMode()
        icon.symbolConfiguration = NSImage.SymbolConfiguration(pointSize: 21, weight: .regular)
        icon.contentTintColor = .secondaryLabelColor
        field.font = .systemFont(ofSize: 22)
        field.drawsBackground = false
        field.isRichText = false
        field.isAutomaticQuoteSubstitutionEnabled = false
        field.isAutomaticDashSubstitutionEnabled = false
        field.allowsUndo = true
        field.isHorizontallyResizable = false
        field.isVerticallyResizable = true
        field.textContainerInset = .zero
        field.textContainer?.lineFragmentPadding = 0
        field.textContainer?.widthTracksTextView = true
        field.autoresizingMask = [.width]
        field.delegate = self
        scroll.drawsBackground = false
        scroll.hasVerticalScroller = true
        scroll.autohidesScrollers = true
        scroll.scrollerStyle = .overlay
        scroll.documentView = field
        hint.font = .systemFont(ofSize: 12)
        hint.textColor = .secondaryLabelColor
        for view in [icon, scroll, hint] {
            editor.addSubview(view)
            view.translatesAutoresizingMaskIntoConstraints = false
        }
        NSLayoutConstraint.activate([
            icon.leadingAnchor.constraint(equalTo: editor.leadingAnchor, constant: 24),
            icon.centerYAnchor.constraint(equalTo: editor.topAnchor, constant: 33),
            icon.widthAnchor.constraint(equalToConstant: 25),
            scroll.leadingAnchor.constraint(equalTo: icon.trailingAnchor, constant: 14),
            scroll.trailingAnchor.constraint(equalTo: editor.trailingAnchor, constant: -24),
            scroll.topAnchor.constraint(equalTo: editor.topAnchor, constant: 19),
            hint.leadingAnchor.constraint(equalTo: scroll.leadingAnchor),
            scroll.bottomAnchor.constraint(equalTo: hint.topAnchor, constant: -1),
            hint.heightAnchor.constraint(equalToConstant: 15),
            hint.bottomAnchor.constraint(equalTo: editor.bottomAnchor, constant: -5),
            hint.trailingAnchor.constraint(equalTo: scroll.trailingAnchor)
        ])
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        show()
        return true
    }

    func toggle() {
        if animation != nil || !panel.isVisible {
            show()
        } else {
            calendarMode.toggle()
            updateMode()
        }
    }

    func show() {
        if animation != nil { dismiss() }
        if field.string.isEmpty { calendarMode = false }
        updateMode()
        let screen = NSScreen.screens.first(where: { $0.frame.contains(NSEvent.mouseLocation) }) ?? NSScreen.main
        if let frame = screen?.visibleFrame {
            let width = min(compactSize.width, frame.width - 24)
            compactFrame = NSRect(x: frame.midX - width / 2, y: frame.midY + frame.height * 0.13,
                                  width: width, height: compactSize.height)
            resizeDraft(on: frame, animated: false)
        }
        if outsideClick == nil {
            outsideClick = NSEvent.addGlobalMonitorForEvents(matching: [.leftMouseDown, .rightMouseDown, .otherMouseDown]) { [weak self] _ in
                self?.dismiss()
            }
        }
        panel.makeKeyAndOrderFront(nil)
        panel.makeFirstResponder(field)
    }

    func resizeDraft(on screen: NSRect, animated: Bool) {
        guard let font = field.font, compactFrame.width > 0 else { return }
        let attributes: [NSAttributedString.Key: Any] = [.font: font]
        let text = field.string as NSString
        let horizontalInsets: CGFloat = 24 + 25 + 14 + 24
        let expand = text.size(withAttributes: attributes).width > compactFrame.width - horizontalInsets
            || field.string.rangeOfCharacter(from: .newlines) != nil
        var target = compactFrame
        if expand {
            let width = min(810, screen.width - 24)
            let measured = text.boundingRect(with: NSSize(width: width - horizontalInsets, height: .greatestFiniteMagnitude),
                                             options: [.usesLineFragmentOrigin, .usesFontLeading], attributes: attributes)
            let height = min(max(140, ceil(measured.height) + 54), min(320, compactFrame.maxY - screen.minY - 12))
            // Shift the original line left while opening more space to its right and below.
            let x = min(max(screen.minX + 12, compactFrame.minX - (width - compactFrame.width) / 3),
                        screen.maxX - width - 12)
            target = NSRect(x: x, y: compactFrame.maxY - height, width: width, height: height)
        }
        if animated && resizeTarget == target { return }
        resizeTimer?.invalidate()
        resizeTarget = target
        let start = panel.frame
        guard animated, start != target, !NSWorkspace.shared.accessibilityDisplayShouldReduceMotion else {
            panel.setFrame(target, display: true)
            return
        }
        let began = CACurrentMediaTime()
        let timer = Timer(timeInterval: 1.0 / 60, repeats: true) { [weak self] timer in
            guard let self else { timer.invalidate(); return }
            let t = min(1, (CACurrentMediaTime() - began) / 0.18)
            let fraction = 1 - pow(1 - t, 3)
            func mix(_ a: CGFloat, _ b: CGFloat) -> CGFloat { a + (b - a) * fraction }
            self.panel.setFrame(NSRect(x: mix(start.minX, target.minX), y: mix(start.minY, target.minY),
                                       width: mix(start.width, target.width), height: mix(start.height, target.height)), display: true)
            if t >= 1 {
                timer.invalidate()
                self.field.scrollRangeToVisible(self.field.selectedRange())
            }
        }
        resizeTimer = timer
        RunLoop.main.add(timer, forMode: .common)
    }

    func dismiss() {
        resizeTimer?.invalidate()
        resizeTarget = nil
        animation?.invalidate()
        animation = nil
        if let monitor = outsideClick { NSEvent.removeMonitor(monitor); outsideClick = nil }
        panel.orderOut(nil)
        panel.isLaunchingOrb = false
        if let frame = restingFrame { panel.setFrame(frame, display: false); restingFrame = nil }
        panel.alphaValue = 1
        if editor.superview == nil, let content = mark.superview {
            editor.frame = content.bounds
            content.addSubview(editor, positioned: .below, relativeTo: mark)
        }
        mark.isHidden = true
        capturedTitle.isHidden = true
        capturedTitle.stringValue = ""
    }

    func updateMode() {
        icon.image = NSImage(systemSymbolName: calendarMode ? "calendar" : "checklist", accessibilityDescription: nil)
        field.placeholder = calendarMode ? "Add to Calendar" : "Add a task to Tara"
        field.setAccessibilityLabel(calendarMode ? "Calendar event" : "Task")
        mark.setAccessibilityLabel(calendarMode ? "Event saved on this Mac" : "Task saved on this Mac")
        updateHint()
    }

    func updateHint() {
        if calendarMode && !field.string.isEmpty {
            do { hint.stringValue = try CalendarInput(field.string).preview }
            catch { hint.stringValue = error.localizedDescription }
        } else { hint.stringValue = state }
    }

    func textDidChange(_ notification: Notification) {
        updateHint()
        if panel.isVisible, let frame = panel.screen?.visibleFrame { resizeDraft(on: frame, animated: true) }
    }

    func animateCapture(_ title: String) {
        guard panel.isVisible, let screen = panel.screen else { return }
        let frame = panel.frame
        resizeTimer?.invalidate()
        restingFrame = frame
        panel.makeFirstResponder(nil)
        // The input row and calendar preview also enforce a minimum width while
        // hidden. Detach the editor for the flight and restore it on dismissal.
        editor.removeFromSuperview()
        capturedTitle.stringValue = title
        // A constrained label contributes its text width to the window's minimum
        // size even when hidden. Lay it out only for the stationary checkmark.
        let titleHeight = capturedTitle.intrinsicContentSize.height
        capturedTitle.frame = NSRect(x: 24, y: (frame.height - titleHeight) / 2,
                                     width: max(0, frame.width - 92), height: titleHeight)
        capturedTitle.isHidden = false
        mark.isHidden = false
        let reduced = NSWorkspace.shared.accessibilityDisplayShouldReduceMotion
        mark.progress = reduced ? 1 : 0
        panel.isLaunchingOrb = !reduced
        NSAccessibility.post(element: mark, notification: .announcementRequested, userInfo: [
            .announcement: calendarMode ? "Event saved on this Mac" : "Task saved on this Mac", .priority: NSAccessibilityPriorityLevel.medium.rawValue
        ])
        let start = CACurrentMediaTime()
        let timer = Timer(timeInterval: 1.0 / 60, repeats: true) { [weak self] _ in
            guard let self else { return }
            let t = CACurrentMediaTime() - start
            if reduced {
                self.panel.alphaValue = 1 - min(1, max(0, (t - 0.45) / 0.15))
                if t >= 0.60 { self.dismiss() }
                return
            }
            let drawDuration = 0.58
            let flightStart = drawDuration + 0.15
            self.mark.progress = min(1, t / drawDuration)
            guard t > flightStart else { return }
            self.capturedTitle.isHidden = true
            let flight = min(1, (t - flightStart) / 0.52)
            let rise = (screen.frame.maxY + 12 - frame.minY) * pow(flight, 2.5)
            // Finish the reciprocal taper during the visible part of the flight.
            let distance = pow(min(1, flight / 0.64), 2.5)
            let remaining = (1 - distance) / (1 + 10 * distance)
            let diameter = self.compactSize.height
            let height = diameter + (frame.height - diameter) * remaining
            let width = diameter + (frame.width - diameter) * remaining
            self.panel.setFrame(NSRect(x: frame.midX - width / 2, y: frame.minY + rise,
                                       width: width, height: height), display: true)
            if flight >= 1 { self.dismiss() }
        }
        animation = timer
        RunLoop.main.add(timer, forMode: .common)
    }

    func textView(_ textView: NSTextView, doCommandBy selector: Selector) -> Bool {
        if selector == #selector(NSResponder.insertTab(_:)) || selector == #selector(NSResponder.insertBacktab(_:)) {
            return true
        }
        if selector == #selector(NSResponder.insertNewline(_:)) {
            submit()
            return true
        }
        if selector == #selector(NSResponder.cancelOperation(_:)) {
            dismiss()
            return true
        }
        return false
    }

    @objc func submit() {
        let text = field.string.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }
        guard text.unicodeScalars.count <= 4000 else { hint.stringValue = "Use 4,000 characters or fewer."; return }
        let entry: Entry
        if calendarMode {
            do { entry = Entry(request_id: UUID().uuidString, text: nil, kind: "calendar", event: try CalendarInput(text).event) }
            catch { hint.stringValue = error.localizedDescription; return }
        } else { entry = Entry(request_id: UUID().uuidString, text: text) }
        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true,
                                                    attributes: [.posixPermissions: 0o700])
            try JSONEncoder().encode(entry).write(to: directory.appendingPathComponent(entry.request_id + ".json"), options: .atomic)
            field.string = ""
            animateCapture(text)
            flush()
        } catch { hint.stringValue = "Couldn’t save this task on your Mac. Try again." }
    }

    func deferSend(_ message: String) {
        sending = false
        state = message
        hint.stringValue = state
        retry?.invalidate()
        retry = Timer.scheduledTimer(withTimeInterval: retryDelay, repeats: false) { [weak self] _ in self?.flush() }
        retryDelay = min(300, retryDelay * 2)
    }

    func flush() {
        guard !sending else { return }
        do {
            guard FileManager.default.fileExists(atPath: directory.path) else { return }
            let files = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: [.creationDateKey])
                .filter { $0.pathExtension == "json" }.sorted {
                    ((try? $0.resourceValues(forKeys: [.creationDateKey]).creationDate) ?? .distantPast) <
                    ((try? $1.resourceValues(forKeys: [.creationDateKey]).creationDate) ?? .distantPast)
                }
            guard let file = files.first else { return }
            let data = try Data(contentsOf: file)
            let entry = try JSONDecoder().decode(Entry.self, from: data)
            sending = true
            DispatchQueue.global(qos: .userInitiated).async {
                do {
                    let token = try deviceKey()
                    self.send(entry, data: data, file: file, token: token)
                } catch {
                    DispatchQueue.main.async { self.deferSend(error.localizedDescription) }
                }
            }
        } catch { deferSend("Local queue unavailable. Tara will retry.") }
    }

    private func send(_ entry: Entry, data: Data, file: URL, token: Data) {
        var request = URLRequest(url: worker, timeoutInterval: 20)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("Bearer " + String(decoding: token, as: UTF8.self), forHTTPHeaderField: "Authorization")
        request.httpBody = data
        session.dataTask(with: request) { data, response, _ in
            DispatchQueue.main.async {
                let status = (response as? HTTPURLResponse)?.statusCode
                let receipt = data.flatMap { try? JSONDecoder().decode(Receipt.self, from: $0) }
                if status == 200 && receipt?.request_id == entry.request_id && receipt?.action == (entry.kind == "calendar" ? "calendar_queued" : "added") {
                    do { try FileManager.default.removeItem(at: file) }
                    catch { self.deferSend("Task accepted. Retrying local cleanup."); return }
                    self.sending = false
                    self.retry?.invalidate()
                    self.retryDelay = 5
                    self.state = receipt?.sync_status == "awaiting_google" ? "Event queued. Connect Google Calendar to Tara." : ""
                    self.updateHint()
                    self.flush()
                } else if [400, 409, 413].contains(status ?? 0) || (status == 200 && receipt?.action == "empty") {
                    // Retain rejected text, and allow later valid entries to proceed.
                    do { try FileManager.default.moveItem(at: file, to: file.deletingPathExtension().appendingPathExtension("rejected")) }
                    catch { self.deferSend("Couldn’t update the local queue."); return }
                    self.sending = false
                    self.state = "Tara rejected an entry. Its text is saved in the local Outbox."
                    self.hint.stringValue = self.state
                    self.flush()
                } else {
                    self.deferSend(status == 401 ? "Queued on this Mac. Tara pairing needs attention." :
                                  "Queued on this Mac. Tara will retry automatically.")
                }
            }
        }.resume()
    }
}

if CommandLine.arguments.dropFirst().elementsEqual(["--pair-hash"]) {
    do { print(SHA256.hash(data: try deviceKey(create: true)).map { String(format: "%02x", $0) }.joined()) }
    catch { fputs(error.localizedDescription + "\n", stderr); exit(1) }
} else {
    let app = NSApplication.shared
    let delegate = App()
    app.setActivationPolicy(.accessory)
    app.delegate = delegate
    app.run()
}
