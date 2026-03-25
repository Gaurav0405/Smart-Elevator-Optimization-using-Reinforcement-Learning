def greedy_policy(positions, requests):
    actions = []

    for pos in positions:
        if requests:
            nearest = min(requests.keys(), key=lambda x: abs(x - pos))

            if pos < nearest:
                actions.append(0)
            elif pos > nearest:
                actions.append(1)
            else:
                actions.append(2)
        else:
            actions.append(2)

    return actions