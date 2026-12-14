# Waypoint
 
A LangGraph agent that turns a plain-English group request into an outing plan using weather, event, Yelp and Reddit data.
 
> *"Me and 3 friends want to do something fun in Toronto this Saturday, budget is $30 each."*

 ## Features
 
- **Natural language input:** extracts city, date, group size, budget and preference
- **Multi-source data:** OpenWeatherMap, Ticketmaster, Yelp, and Reddit (via Tavily)
- **Live agent trail:** streams each step to the browser as it finishes
- **Structured itinerary:** the model is prompted to use only retrieved data


## Getting started
 
```bash
cd backend
pip install -r requirements.txt
```
 
Create `backend/.env`:
 
```
GROQ_API_KEY=
WEATHER_API_KEY=
TICKETMASTER_API_KEY=
YELP_API_KEY=
TAVILY_API_KEY=
```
 
Then run the app and open http://localhost:5001.
 
```bash
python3 app.py
```

## Architecture Diagram
![Architecture Diagram](./docs/architecture-diagram.png)

 
## Engineering Decisions
- **Forecast over current weather:** plans are based on the weather for the requested day, not today.
- **Tavily for Reddit:** replaced the originally planned direct Reddit API access.
- **No guessed ticket prices:** missing Ticketmaster prices are displayed as "Price Unavailable", with the source link.

## Documentation
- [Project Slides](docs/Waypoint-Slides.pdf)
- [Project Report & Development Journal](docs/Waypoint-Project-Report.pdf)
