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

struct CaptureError: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}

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
    let text: String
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
        NSColor.labelColor.setStroke()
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

final class CapturePanel: NSPanel {
    var isLaunchingOrb = false
    override func constrainFrameRect(_ frameRect: NSRect, to screen: NSScreen?) -> NSRect {
        isLaunchingOrb ? frameRect : super.constrainFrameRect(frameRect, to: screen)
    }
    override var canBecomeKey: Bool { true }
}

final class App: NSObject, NSApplicationDelegate, NSTextFieldDelegate, NSWindowDelegate {
    let panel = CapturePanel(contentRect: NSRect(x: 0, y: 0, width: 550, height: 68),
                             styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
    let editor = NSView()
    let mark = ConfirmationMark()
    var outsideClick: Any?
    let capturedTitle = NSTextField(labelWithString: "")
    var animation: Timer?
    var restingFrame: NSRect?
    let field = NSTextField()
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
            panel.contentView = glass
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
        capturedTitle.translatesAutoresizingMaskIntoConstraints = false
        capturedTitle.isHidden = true
        content.addSubview(capturedTitle)
        NSLayoutConstraint.activate([
            mark.widthAnchor.constraint(equalToConstant: 44),
            mark.heightAnchor.constraint(equalToConstant: 44),
            mark.trailingAnchor.constraint(equalTo: content.trailingAnchor, constant: -12),
            mark.centerYAnchor.constraint(equalTo: content.centerYAnchor),
            capturedTitle.leadingAnchor.constraint(equalTo: editor.leadingAnchor, constant: 24),
            capturedTitle.trailingAnchor.constraint(equalTo: editor.trailingAnchor, constant: -68),
            capturedTitle.centerYAnchor.constraint(equalTo: content.centerYAnchor)
        ])
        panel.delegate = self
        panel.title = "Tara Capture"
        panel.setAccessibilityLabel("Tara Capture")
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = true
        panel.level = .floating
        panel.hidesOnDeactivate = false
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .transient]
        let icon = NSImageView(image: NSImage(systemSymbolName: "checklist", accessibilityDescription: nil)!)
        icon.symbolConfiguration = NSImage.SymbolConfiguration(pointSize: 21, weight: .regular)
        icon.contentTintColor = .secondaryLabelColor
        field.placeholderString = "Add a task to Tara"
        field.setAccessibilityLabel("Task")
        field.font = .systemFont(ofSize: 22)
        field.isBordered = false
        field.drawsBackground = false
        field.focusRingType = .none
        field.cell?.usesSingleLineMode = true
        field.delegate = self
        field.target = self
        field.action = #selector(submit)
        hint.font = .systemFont(ofSize: 12)
        hint.textColor = .secondaryLabelColor
        for view in [icon, field, hint] {
            editor.addSubview(view)
            view.translatesAutoresizingMaskIntoConstraints = false
        }
        NSLayoutConstraint.activate([
            icon.leadingAnchor.constraint(equalTo: editor.leadingAnchor, constant: 24),
            icon.centerYAnchor.constraint(equalTo: field.centerYAnchor),
            icon.widthAnchor.constraint(equalToConstant: 25),
            field.leadingAnchor.constraint(equalTo: icon.trailingAnchor, constant: 14),
            field.trailingAnchor.constraint(equalTo: editor.trailingAnchor, constant: -24),
            field.topAnchor.constraint(equalTo: editor.topAnchor, constant: 19),
            hint.leadingAnchor.constraint(equalTo: field.leadingAnchor),
            hint.topAnchor.constraint(equalTo: field.bottomAnchor, constant: 3),
            hint.trailingAnchor.constraint(equalTo: field.trailingAnchor)
        ])
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        show()
        return true
    }

    func toggle() {
        if animation != nil { dismiss(); show() } else if panel.isVisible { dismiss() } else { show() }
    }

    func show() {
        if animation != nil { dismiss() }
        hint.stringValue = state
        let screen = NSScreen.screens.first(where: { $0.frame.contains(NSEvent.mouseLocation) }) ?? NSScreen.main
        if let frame = screen?.visibleFrame {
            panel.setFrameOrigin(NSPoint(x: frame.midX - panel.frame.width / 2, y: frame.midY + frame.height * 0.13))
        }
        if outsideClick == nil {
            outsideClick = NSEvent.addGlobalMonitorForEvents(matching: [.leftMouseDown, .rightMouseDown, .otherMouseDown]) { [weak self] _ in
                self?.dismiss()
            }
        }
        panel.makeKeyAndOrderFront(nil)
        panel.makeFirstResponder(field)
    }

    func windowDidResignKey(_ notification: Notification) {
        if panel.isVisible && (outsideClick != nil || animation != nil) { dismiss() }
    }

    func dismiss() {
        animation?.invalidate()
        animation = nil
        if let monitor = outsideClick { NSEvent.removeMonitor(monitor); outsideClick = nil }
        panel.orderOut(nil)
        panel.isLaunchingOrb = false
        if let frame = restingFrame { panel.setFrame(frame, display: false); restingFrame = nil }
        panel.alphaValue = 1
        editor.isHidden = false
        mark.isHidden = true
        capturedTitle.isHidden = true
        capturedTitle.stringValue = ""
    }

    func controlTextDidChange(_ notification: Notification) {
        hint.stringValue = state
    }

    func animateCapture(_ title: String) {
        guard panel.isVisible, let screen = panel.screen else { return }
        let frame = panel.frame
        restingFrame = frame
        panel.makeFirstResponder(nil)
        editor.isHidden = true
        capturedTitle.stringValue = title
        capturedTitle.isHidden = false
        mark.isHidden = false
        let reduced = NSWorkspace.shared.accessibilityDisplayShouldReduceMotion
        mark.progress = reduced ? 1 : 0
        panel.isLaunchingOrb = !reduced
        NSAccessibility.post(element: mark, notification: .announcementRequested, userInfo: [
            .announcement: "Task saved on this Mac", .priority: NSAccessibilityPriorityLevel.medium.rawValue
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
            // Tie width to distance traveled so each edge traces a reciprocal curve.
            let width = max(frame.height, frame.width / (1 + rise / (frame.height * 0.30)))
            self.panel.setFrame(NSRect(x: frame.midX - width / 2, y: frame.minY + rise,
                                       width: width, height: frame.height), display: true)
            if flight >= 1 { self.dismiss() }
        }
        animation = timer
        RunLoop.main.add(timer, forMode: .common)
    }

    func control(_ control: NSControl, textView: NSTextView, doCommandBy selector: Selector) -> Bool {
        if selector == #selector(NSResponder.cancelOperation(_:)) {
            dismiss()
            return true
        }
        return false
    }

    @objc func submit() {
        let text = field.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }
        guard text.unicodeScalars.count <= 4000 else { hint.stringValue = "Use 4,000 characters or fewer."; return }
        let entry = Entry(request_id: UUID().uuidString, text: text)
        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true,
                                                    attributes: [.posixPermissions: 0o700])
            try JSONEncoder().encode(entry).write(to: directory.appendingPathComponent(entry.request_id + ".json"), options: .atomic)
            field.stringValue = ""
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
                if status == 200 && receipt?.request_id == entry.request_id && receipt?.action == "added" {
                    do { try FileManager.default.removeItem(at: file) }
                    catch { self.deferSend("Task accepted. Retrying local cleanup."); return }
                    self.sending = false
                    self.retry?.invalidate()
                    self.retryDelay = 5
                    self.state = ""
                    self.hint.stringValue = ""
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
