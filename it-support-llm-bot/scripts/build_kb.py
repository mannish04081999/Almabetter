"""Builds the curated IT-support knowledge base (data/it_kb.jsonl).

Each entry is a helpdesk-style article written as a question + resolution.
These are used two ways in the notebook:
  1. as high-quality instruction pairs mixed into the fine-tuning set, and
  2. as the retrieval corpus for the RAG layer (so answers are grounded).

Run:  python scripts/build_kb.py
"""
import json
from pathlib import Path

KB = [
    # ---------------- Accounts & passwords ----------------
    ("accounts", "How do I reset my forgotten Windows domain password?",
     "Use the self-service password reset portal from any device (or the 'Reset password' link on the sign-in screen if enabled). Verify with your registered phone or authenticator app, choose a new password that meets policy (at least 12 characters, not reused), then lock and unlock your PC while connected to the office network or VPN so the new password syncs. If you are not enrolled in self-service reset, raise a ticket with the service desk; they will verify your identity before resetting it."),
    ("accounts", "My account is locked out after too many wrong passwords. What should I do?",
     "Lockouts usually clear automatically after the lockout window (commonly 15–30 minutes). Before retrying, update any saved credentials that may be using an old password: phone mail apps, mapped drives, Windows Credential Manager and saved Wi-Fi profiles, because these keep retrying in the background and re-lock the account. If you need access sooner, contact the service desk to unlock it after identity verification."),
    ("accounts", "How do I set up multi-factor authentication (MFA) on a new phone?",
     "Install the authenticator app on the new phone, then sign in to your account security page (e.g. My Sign-Ins / Security info) from a computer, choose 'Add sign-in method', select Authenticator app and scan the QR code with the new phone. Test a sign-in, then remove the old device from the list. If the old phone is lost and you cannot sign in, the service desk must reset your MFA registration after verifying your identity."),
    ("accounts", "I am getting MFA push notifications I did not request. Is that a problem?",
     "Yes. Unexpected MFA prompts usually mean someone already has your password and is trying to sign in. Deny every prompt you did not start, change your password immediately, and report it to the security team or service desk as a security incident so they can review sign-in logs and revoke active sessions."),
    ("accounts", "What makes a strong password under company policy?",
     "Use a long passphrase of at least 12–14 characters, ideally several unrelated words, that you do not reuse on any other site. Avoid names, dates and keyboard patterns. Store it in the approved password manager rather than writing it down, and enable MFA wherever it is available."),

    # ---------------- Email & Outlook ----------------
    ("email", "Outlook is stuck on 'Disconnected' or 'Trying to connect'. How do I fix it?",
     "First check that you have internet access and are not in Work Offline mode (Send/Receive tab > Work Offline should not be highlighted). Restart Outlook, then restart the PC. If it persists, sign out of and back into Office (File > Office Account), clear cached credentials in Windows Credential Manager entries for Outlook/Office, and test Outlook on the web. If webmail works but the desktop client does not, create a new Outlook profile from Control Panel > Mail > Show Profiles."),
    ("email", "Outlook search is not returning results. What can I do?",
     "Search depends on Windows indexing. Go to File > Options > Search > Indexing Options and check that Outlook is listed and indexing is complete. If results are still missing, choose Advanced > Rebuild to rebuild the index (it can take several hours; leave Outlook open). In the meantime, Outlook on the web search is unaffected."),
    ("email", "My mailbox is full. How do I free up space?",
     "Empty Deleted Items and Junk, then sort folders by size to find large attachments. Save needed attachments to OneDrive or SharePoint and delete the emails, use Clean Up Conversation to remove redundant replies, and enable the online archive if your organisation provides one. Check usage under File > Info > Mailbox Settings."),
    ("email", "How do I recognise and report a phishing email?",
     "Warning signs include urgent or threatening language, unexpected attachments or invoices, sender addresses that do not match the display name, links whose hover URL points to an unfamiliar domain, and requests for passwords or payments. Do not click links or open attachments. Use the 'Report phishing' button in Outlook (or forward as an attachment to the security mailbox), then delete it. If you already clicked or entered credentials, change your password immediately and tell the service desk."),
    ("email", "How do I set an out-of-office automatic reply?",
     "In Outlook desktop go to File > Automatic Replies, select 'Send automatic replies', optionally set a start and end time, and write separate messages for inside and outside your organisation. In Outlook on the web, go to Settings > Mail > Automatic replies."),
    ("email", "How do I add a shared mailbox to Outlook?",
     "Once you have been granted access, shared mailboxes usually appear automatically in the folder pane within an hour after restarting Outlook. If not, go to File > Account Settings > Account Settings, select your account > Change > More Settings > Advanced, and add the mailbox. In Outlook on the web, right-click Folders and choose 'Add shared folder or mailbox'."),

    # ---------------- Network, Wi-Fi & VPN ----------------
    ("network", "My laptop connects to Wi-Fi but there is no internet. How do I troubleshoot?",
     "Check whether other devices on the same network have internet; if not, the issue is the network or ISP. On your laptop, turn Wi-Fi off and on, forget and rejoin the network, and restart the PC. Then open Command Prompt and run 'ipconfig /release', 'ipconfig /renew' and 'ipconfig /flushdns'. If you get a 169.254.x.x address, the laptop is not receiving an address from DHCP — report it with your location and the network name."),
    ("network", "The VPN will not connect. What should I check?",
     "Confirm you have working internet without the VPN, that your password has not expired and MFA is approved. Fully quit and restart the VPN client, then try a different network such as a phone hotspot, because some hotel or public networks block VPN traffic. Make sure the client is the current approved version. If it still fails, note the exact error message and time and send them to the service desk."),
    ("network", "The VPN is connected but internal sites and shared drives will not open.",
     "This is usually DNS. Disconnect and reconnect the VPN, run 'ipconfig /flushdns', and try opening the resource by its full name (e.g. server.company.local). Check that the shared drive mapping uses the correct path. If only one internal site fails, the problem is likely that site rather than your VPN; report the URL."),
    ("network", "Internet is very slow. How can I check where the problem is?",
     "Run a speed test on a wired connection and on Wi-Fi to compare. Move closer to the access point or use the 5 GHz band, pause large uploads such as cloud sync, and close bandwidth-heavy apps. Restart your home router if working remotely. If only company apps are slow while connected to VPN, report it with speed-test results to the service desk."),
    ("network", "How do I find my computer's IP address and hostname?",
     "On Windows open Command Prompt and run 'ipconfig' for the IP address and 'hostname' for the computer name. On macOS go to System Settings > Network > (your connection) > Details, or run 'ipconfig getifaddr en0' in Terminal. The hostname is under System Settings > General > Sharing."),

    # ---------------- Printers ----------------
    ("printers", "My print jobs are stuck in the queue. How do I clear them?",
     "Open Settings > Bluetooth & devices > Printers & scanners, select the printer and open the print queue, then cancel all documents. If jobs will not delete, open Services, stop 'Print Spooler', delete the files in C:\\Windows\\System32\\spool\\PRINTERS, and start the spooler again (requires admin rights — otherwise the service desk can do it remotely). Then send a test page."),
    ("printers", "How do I add an office network printer?",
     "Connect to the office network or VPN, open Settings > Printers & scanners > Add device, and choose the printer by its label name. If it is not listed, select 'The printer that I want isn't listed' and enter the print server path shown on the printer label (e.g. \\\\printserver\\Floor2-HP). On managed devices you can also install printers from the Company Portal / Software Center."),
    ("printers", "The printer prints blank or streaky pages.",
     "Check toner or ink levels in the printer's display, then remove and gently shake the toner cartridge. Run the printer's built-in cleaning or calibration cycle and print a configuration page. If the configuration page is also faulty, it is a hardware issue: raise a ticket with the printer asset tag so facilities can service it."),

    # ---------------- Windows / endpoint ----------------
    ("windows", "My computer is running very slowly. What should I try first?",
     "Restart the computer (many issues come from weeks of uptime). Open Task Manager (Ctrl+Shift+Esc) and sort by CPU, Memory and Disk to find the app causing load. Close unused browser tabs, disable unnecessary startup apps in Task Manager > Startup apps, make sure at least 10–15% of the disk is free, and install pending Windows updates. If a corporate security scan is running it will finish on its own."),
    ("windows", "Windows Update keeps failing. How do I fix it?",
     "Restart and try again, ensure you have at least 20 GB free disk space, and run Settings > System > Troubleshoot > Other troubleshooters > Windows Update. Note the error code (e.g. 0x80070002). On managed devices updates are controlled centrally, so if it keeps failing send the error code to the service desk rather than resetting update components yourself."),
    ("windows", "I am seeing a blue screen (BSOD). What information should I collect?",
     "Write down or photograph the stop code shown (e.g. MEMORY_MANAGEMENT or a QR code), note what you were doing and whether new hardware, drivers or updates were installed recently. Restart; if it recurs, raise a ticket with the stop code and frequency. Repeated blue screens can indicate failing memory, storage or drivers, so back up work to OneDrive in the meantime."),
    ("windows", "How do I take a screenshot to attach to a support ticket?",
     "On Windows press Windows+Shift+S, select an area, and paste it into the ticket or email. Print Screen copies the whole screen. On macOS press Cmd+Shift+4 to select an area or Cmd+Shift+3 for the full screen; the image is saved to the Desktop."),
    ("windows", "My laptop will not turn on.",
     "Connect the original charger and check the charging light, leave it charging for 15 minutes, then hold the power button for 15–20 seconds to force a reset and press it again. Disconnect docks and external devices. If there is still no sign of life, raise a hardware ticket with the asset tag; do not open the device yourself."),
    ("windows", "My external monitor is not detected.",
     "Check that the cable is firmly connected at both ends and the monitor's input source is correct. Press Windows+P and select Extend or Duplicate, then go to Settings > System > Display > Detect. Try a different cable or port, and update the dock firmware/display driver from the Company Portal. If using a USB-C dock, make sure it is connected to the laptop's Thunderbolt/USB-C port that supports video."),

    # ---------------- macOS ----------------
    ("macos", "An app on my Mac is frozen. How do I force quit it?",
     "Press Option+Cmd+Esc, select the app and click Force Quit, or Apple menu > Force Quit. If the whole Mac is unresponsive, hold the power button for about 10 seconds to shut down and then restart. Report it if the same app freezes repeatedly."),
    ("macos", "My Mac is low on storage. How do I free space?",
     "Open Apple menu > System Settings > General > Storage to see what is using space and use the recommendations (Store in iCloud, Optimise storage, Empty Trash automatically). Delete old downloads and large files, and keep work files in OneDrive with Files On-Demand so they are not all stored locally."),

    # ---------------- Software & licensing ----------------
    ("software", "How do I install approved software on my work laptop?",
     "Open the Company Portal (Windows) or Self Service (Mac) and install the application from the catalogue; this does not need admin rights. If the software you need is not listed, submit a software request ticket with the product name, version, business justification and your manager's approval so it can be security-reviewed and licensed."),
    ("software", "Microsoft Office says it is unlicensed or 'Product deactivated'.",
     "Open any Office app, go to File > Account, sign out, close all Office apps, then reopen and sign in with your work account. Make sure you have been assigned an Office licence (your manager or the service desk can confirm). If it persists, run Quick Repair from Settings > Apps > Microsoft 365 > Modify."),
    ("software", "Microsoft Teams is not loading or shows a white screen.",
     "Quit Teams fully (right-click the tray icon > Quit), then clear the Teams cache: on new Teams, go to Settings > Apps > Microsoft Teams > Advanced options > Reset; on classic Teams delete the contents of %appdata%\\Microsoft\\Teams. Restart Teams and sign in. Teams on the web (teams.microsoft.com) is a quick workaround."),
    ("software", "My microphone or camera is not working in Teams or Zoom.",
     "Check that the correct device is selected in the app's device settings and that it is not muted by a hardware switch or keyboard key. In Windows Settings > Privacy & security > Camera/Microphone, make sure access is allowed for desktop apps. Close other apps that might be using the camera, unplug and reconnect USB headsets, and restart the app."),
    ("software", "OneDrive is not syncing. What should I do?",
     "Click the OneDrive cloud icon to see the error. Check that you are signed in, have free OneDrive and disk space, and that file names do not contain unsupported characters or exceed path length limits. Pause and resume sync, then restart OneDrive. As a last resort, reset it by running 'onedrive.exe /reset' and starting OneDrive again; files already in the cloud are not deleted."),
    ("software", "I accidentally deleted a file from OneDrive or SharePoint. Can I recover it?",
     "Yes, usually. Open OneDrive or the SharePoint site in the browser and check the Recycle Bin; deleted items are kept for around 93 days. For overwritten files, right-click the file > Version history to restore an earlier version. If it is not there, the service desk may be able to restore from backup."),

    # ---------------- Security ----------------
    ("security", "I think my computer has a virus or malware. What should I do?",
     "Disconnect from the network (turn off Wi-Fi or unplug the cable) to prevent spreading, do not enter any passwords, and contact the service desk or security team immediately. Do not try to remove it yourself or delete files. Note what you saw (pop-ups, ransom note, unusual files) and when it started."),
    ("security", "I clicked a link in a suspicious email. What now?",
     "Do not enter any further information. If you entered your password, change it immediately from a different trusted device and approve no unexpected MFA prompts. Report the email with the Report phishing button and contact the service desk so they can check your account sign-ins and device. Reporting quickly limits the damage, and you will not be blamed for reporting."),
    ("security", "Is it safe to use a USB drive I found?",
     "No. Unknown USB drives can carry malware that runs when plugged in. Hand it to IT or security without connecting it. Use only company-issued encrypted drives or OneDrive/SharePoint for transferring files."),
    ("security", "How should I share files securely with an external partner?",
     "Use OneDrive or SharePoint sharing with 'Specific people' and an expiry date rather than email attachments or personal cloud accounts. Do not use 'Anyone with the link' for confidential data. For highly sensitive data, follow your data-classification policy and apply sensitivity labels or encryption."),
    ("security", "My laptop was lost or stolen. What should I do?",
     "Report it to the service desk and security team immediately, even outside office hours, so the device can be locked or wiped remotely and your sessions revoked. Change your password from another device. If it was stolen, also file a police report and share the reference number with IT."),

    # ---------------- Hardware & access ----------------
    ("hardware", "How do I request a new laptop, monitor or accessory?",
     "Submit a hardware request through the IT service portal, selecting the item from the catalogue and including your manager's approval. Standard accessories such as keyboards and headsets are usually available from the IT desk; laptops are refreshed on a lifecycle (typically every 3–4 years) unless the device is faulty."),
    ("hardware", "My laptop battery drains very quickly.",
     "Lower screen brightness, close heavy apps and browser tabs, and use the battery saver mode. Check Settings > System > Power & battery > Battery usage to see which apps consume the most. If the battery health is poor (it no longer holds a charge or swells), stop using it and raise a hardware ticket for replacement."),
    ("hardware", "My keyboard or mouse is not working.",
     "For wireless devices, replace or charge the batteries, toggle the power switch, and re-pair via Bluetooth settings or reinsert the USB receiver. For wired devices, try another USB port. Test on another computer to see whether the device or the PC is at fault."),
    ("access", "How do I get access to a shared drive or SharePoint site?",
     "Request access through the IT service portal, naming the exact folder or site, the level of access (read or edit) and the business reason. Access must be approved by the data owner or your manager. For SharePoint you can also click 'Request access' on the site, which notifies the owner directly."),
    ("access", "A new employee is starting next week. How do I set up their IT access?",
     "The manager should submit a new-starter request in the IT service portal at least five working days before the start date, including name, role, department, start date, required hardware, software and system access. IT will create the account, assign licences and prepare the device; the new starter receives credentials on day one."),

    # ---------------- Service desk process ----------------
    ("process", "How do I raise an IT support ticket?",
     "Use the IT service portal, email the service desk, or call for urgent issues. Include a clear summary, what you were doing, the exact error message, screenshots, your device name or asset tag, and how many people are affected. Good detail speeds up resolution because the ticket can be routed to the right team first time."),
    ("process", "What is the difference between an incident and a service request?",
     "An incident is an unplanned interruption or reduction in quality of a service, such as Outlook not working or a laptop crash, and the goal is to restore service quickly. A service request is a planned, standard request such as new software, access, or hardware. They follow different workflows and target times in ITIL-based service management."),
    ("process", "How are ticket priorities decided?",
     "Priority is normally based on impact (how many users or how critical the service) and urgency (how quickly it affects the business). For example, a company-wide email outage is critical, a single user unable to work is high, and a cosmetic issue with a workaround is low. Critical issues should be phoned in, not only emailed."),
    ("process", "What are the IT service desk hours and how do I get help after hours?",
     "Service desk hours vary by organisation; check the IT portal for your local hours. For after-hours critical incidents (such as security incidents or business-wide outages) use the on-call phone number listed on the portal. Non-urgent issues can be logged in the portal at any time and will be picked up next business day."),
]


def main():
    out = Path(__file__).resolve().parents[1] / "data" / "it_kb.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for i, (cat, q, a) in enumerate(KB, 1):
            f.write(json.dumps({"id": f"KB{i:03d}", "category": cat,
                                "question": q, "answer": a}, ensure_ascii=False) + "\n")
    print(f"wrote {len(KB)} articles to {out}")


if __name__ == "__main__":
    main()
