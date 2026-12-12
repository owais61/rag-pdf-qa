"""Build the synthetic evaluation document (fictional company, fictional facts).

    pip install reportlab && python -m eval.make_handbook

It contains many similar-looking rules on purpose, so retrieval has to tell them apart.
"""

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate

SECTIONS = {
    "Annual Leave": [
        "Full-time staff receive 22 days of annual leave in each calendar year.",
        "Interns receive 1 day of leave for every completed month.",
        "Unused annual leave may roll over, up to a ceiling of 8 days.",
        "Requests longer than five working days must be filed three weeks in advance.",
    ],
    "Sickness and Family Leave": [
        "Staff may take 10 days of sick leave a year, and these never roll over.",
        "A doctor's note is needed when an illness lasts more than two consecutive days.",
        "The primary caregiver of a newborn or adopted child gets 26 weeks of paid leave.",
        "The secondary caregiver gets 4 weeks of paid leave, to be used within six months.",
        "Bereavement leave is 5 days for a close relative.",
    ],
    "Working Hours and Remote Work": [
        "Core collaboration hours run from 11:00 to 16:00 India time.",
        "Employees must attend the office on Tuesdays and Thursdays.",
        "Fully remote arrangements require written approval from a department head.",
        "Staff may work from another country for at most 30 days in a year.",
        "A one-time home office grant of INR 18,000 is paid after probation.",
    ],
    "Probation and Exit": [
        "New joiners serve a probation period of four months.",
        "During probation either side may end employment with 15 days of notice.",
        "After confirmation the notice period is 60 days.",
        "Managers at level M2 and above serve a notice period of 90 days.",
        "Final settlement is paid within 45 days of the last working day.",
    ],
    "Expenses and Travel": [
        "Claims must be submitted within 21 days of spending the money.",
        "Domestic hotel stays are capped at INR 6,500 per night.",
        "International hotel stays are capped at USD 180 per night.",
        "The daily meal allowance is INR 1,200 inside India and USD 55 abroad.",
        "Business class is allowed only on flights longer than eight hours.",
    ],
    "Pay and Benefits": [
        "Salaries are credited on the last working day of every month.",
        "Health insurance covers each employee for INR 7,00,000 per year.",
        "Parents can be added to the health cover for a premium of INR 9,000 a year.",
        "The performance bonus is decided each April and paid with May salary.",
        "Each person has a yearly certification budget of INR 35,000.",
        "Leaving within 12 months of a funded certification means repaying half its cost.",
    ],
    "Information Security": [
        "Passwords must have at least 14 characters.",
        "Laptops lock automatically after five minutes without activity.",
        "A lost or stolen device must be reported to the security desk within 2 hours.",
        "Customer data must never be copied to personal storage or USB drives.",
        "Access rights are reviewed every quarter by system owners.",
    ],
    "Product Plans": [
        "The Basic plan costs INR 799 per user each month and includes 20 GB of storage.",
        "The Growth plan costs INR 1,999 per user each month and includes 200 GB of storage.",
        "The Scale plan is priced on request and includes unlimited storage.",
        "Yearly billing gives a discount of 15 percent.",
        "A free evaluation lasts 21 days and needs no credit card.",
    ],
    "Refunds and Cancellation": [
        "Yearly subscriptions can be refunded in full within 10 days of purchase.",
        "Monthly subscriptions are never refunded, but can be cancelled at any time.",
        "Approved refunds reach the original payment method in 7 working days.",
        "Data of a cancelled account is kept for 60 days and then erased.",
    ],
    "Support and Reliability": [
        "Basic customers get a first reply by email within two business days.",
        "Growth customers get a first reply within 8 hours.",
        "Scale customers get a first reply within 1 hour, at any time of day.",
        "The promised uptime is 99.5 percent for Growth and 99.95 percent for Scale.",
        "Planned maintenance happens on the first Sunday of the month from 01:00 to 03:00.",
        "Backups run every 6 hours and are retained for 35 days.",
    ],
}


def main(path="eval/data/handbook.pdf"):
    styles = getSampleStyleSheet()
    story = []
    for number, (title, lines) in enumerate(SECTIONS.items(), start=1):
        story.append(Paragraph(f"{number}. {title}", styles["Heading1"]))
        story += [Paragraph(line, styles["BodyText"]) for line in lines]
        if number % 2 == 0:
            story.append(PageBreak())
    SimpleDocTemplate(path, pagesize=A4, invariant=True).build(story)


if __name__ == "__main__":
    main()
