def estimate(ratings, asked_chances, wanted_chances):
    # ratings[i]: what the i-th person you asked said (1 to 10)
    # asked_chances[i]: how common their kind is in the crowd you asked
    # wanted_chances[i]: how common their kind is in the crowd you want
    # return the average rating you'd expect in the crowd you want
    ans, length = 0.0, len(ratings)
    for i in range(length):
        ans += wanted_chances[i] / asked_chances[i] * ratings[i]
    return ans / length
