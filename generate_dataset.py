import random

hostels = [
    "Boys Hostel A",
    "Girls Hostel B",
    "International Hostel",
]

labs = [
    "AI Lab",
    "Physics Lab",
    "Computer Lab",
    "IoT Lab",
]

questions = []

for i in range(250):

    hostel = random.choice(hostels)
    lab = random.choice(labs)

    questions.extend([

        f"Q: Is hostel available?",
        f"A: Yes, {hostel} is available for students.",

        f"Q: Which labs are available?",
        f"A: Students can use the {lab}.",

        f"Q: Is WiFi available?",
        f"A: Yes, high-speed WiFi is available on campus.",

        f"Q: Does college provide placement?",
        f"A: Yes, placement assistance is provided.",

    ])

with open(
    "college_faq_dataset.txt",
    "w",
    encoding="utf-8"
) as f:

    for line in questions:
        f.write(line + "\n")

print("Dataset created successfully")